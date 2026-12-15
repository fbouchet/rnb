"""
RnB Agent Facade

Provides a single, unified interface for creating and interacting with
RnB-backed LLM agents. This facade simplifies the multi-component setup
into a clean API while supporting dependency injection for testing.

The RnBAgent encapsulates:
- Personality state management (M.A)
- Memory system (M.U, M.S, M.T)
- Influence operators (Behavioral Engine)
- LLM integration

Usage:
    from rnb import RnBAgent
    
    # Simple creation from adjectives
    agent = RnBAgent.create(
        agent_id="tutor_001",
        adjectives=["organized", "friendly", "thorough"]
    )
    
    # Interact
    response = agent.respond("Explain recursion")
    
    # Update dynamic state
    agent.update_mood(energy=-0.1)  # Fatigue after interaction
    
    # Access personality
    print(f"Conscientiousness: {agent.get_trait(Trait.CONSCIENTIOUSNESS)}")

For testing, components can be injected:
    agent = RnBAgent(
        agent_id="test",
        config=config,
        _personality_store=mock_store,  # Injected mock
        _llm_client=mock_llm            # Injected mock
    )

Reference: This facade implements the simplified interface proposed
for RnB framework usability while maintaining full access to underlying
components when needed.
"""

import logging
from typing import Optional

from .config import RnBConfig, OperatorConfig
from .personality import (
    PersonalityState,
    PersonalityStateStore,
    AgentManager,
    RedisBackend,
    Trait,
    MoodDimension,
    AffectDimension,
    AgentNotFoundError,
    AgentAlreadyExistsError,
)
from .personality.factory import PersonalityStateFactory
from .influence import (
    InfluenceContext,
    OperatorRegistry,
    GlossBasedInfluence,
)
from .influence.trait_based import StructureInfluence, DetailOrientedInfluence, EnthusiasmInfluence
from .influence.affect_based import CooperationVerbosityInfluence, CooperationHelpfulnessInfluence
from .influence.mood_based import EnergyLengthInfluence, HappinessToneInfluence
from .memory import MemoryStore, MemoryType
from .llm import LLMClient, ModelProvider


logger = logging.getLogger(__name__)


class RnBAgent:
    """
    Unified facade for RnB-backed LLM agents.
    
    Provides a simple API for:
    - Creating agents with personality from adjectives, traits, or archetypes
    - Generating responses with personality-consistent behavior
    - Managing dynamic state (moods, affects)
    - Accessing memories (user preferences, session history, task state)
    
    The agent manages its own lifecycle and can be persisted to Redis
    for later retrieval.
    
    Attributes:
        agent_id: Unique identifier for this agent
        config: Configuration object (or defaults)
    
    Example:
        # Quick start
        agent = RnBAgent.create("tutor", adjectives=["organized", "patient"])
        response = agent.respond("What is machine learning?")
        
        # With custom config
        config = RnBConfig.from_yaml("my_config.yaml")
        agent = RnBAgent.create("tutor", adjectives=["organized"], config=config)
        
        # Retrieve existing agent
        agent = RnBAgent.load("tutor", config=config)
    """
    
    def __init__(
        self,
        agent_id: str,
        config: Optional[RnBConfig] = None,
        # Dependency injection for testing
        _personality_store: Optional[PersonalityStateStore] = None,
        _memory_store: Optional[MemoryStore] = None,
        _operator_registry: Optional[OperatorRegistry] = None,
        _llm_client: Optional[LLMClient] = None,
        _factory: Optional[PersonalityStateFactory] = None,
    ):
        """
        Initialize RnBAgent.
        
        For normal usage, prefer the factory methods (create, load) over
        direct instantiation.
        
        Args:
            agent_id: Unique identifier for this agent
            config: RnBConfig instance (uses defaults if None)
            _personality_store: Injected PersonalityStateStore (testing)
            _memory_store: Injected MemoryStore (testing)
            _operator_registry: Injected OperatorRegistry (testing)
            _llm_client: Injected LLMClient (testing)
            _factory: Injected PersonalityStateFactory (testing)
        """
        self.agent_id = agent_id
        self.config = config or RnBConfig.from_default()
        
        # Initialize or use injected components
        self._store = _personality_store or self._create_personality_store()
        self._manager = AgentManager(self._store)
        self._memory = _memory_store or self._create_memory_store()
        self._registry = _operator_registry or self._create_operator_registry()
        self._llm = _llm_client or self._create_llm_client()
        self._factory = _factory or PersonalityStateFactory.from_default_resources()
        
        logger.debug(f"RnBAgent initialized: {agent_id}")
    
    # ==========================================================================
    # Factory Methods
    # ==========================================================================
    
    @classmethod
    def create(
        cls,
        agent_id: str,
        adjectives: Optional[list[str]] = None,
        traits: Optional[dict[Trait, float]] = None,
        archetype: Optional[str] = None,
        moods: Optional[dict[MoodDimension, float]] = None,
        affects: Optional[dict[AffectDimension, float]] = None,
        config: Optional[RnBConfig] = None,
        # Dependency injection
        _personality_store: Optional[PersonalityStateStore] = None,
        _memory_store: Optional[MemoryStore] = None,
        _operator_registry: Optional[OperatorRegistry] = None,
        _llm_client: Optional[LLMClient] = None,
    ) -> "RnBAgent":
        """
        Create a new agent with specified personality.
        
        Personality can be specified via (in order of precedence):
        1. adjectives: Natural language personality descriptors
        2. archetype: Predefined personality profile name
        3. traits: Direct FFM trait values
        
        If none specified, creates agent with neutral personality.
        
        Args:
            agent_id: Unique identifier (must not exist)
            adjectives: List of personality adjectives (e.g., ["organized", "friendly"])
            traits: Dict of Trait -> float values in [-1, 1]
            archetype: Name of predefined archetype (e.g., "helpful_assistant")
            moods: Initial mood values (optional)
            affects: Initial affect values (optional)
            config: Configuration (uses defaults if None)
            _personality_store: Injected store (testing)
            _memory_store: Injected memory (testing)
            _operator_registry: Injected registry (testing)
            _llm_client: Injected LLM (testing)
            
        Returns:
            Configured RnBAgent instance
            
        Raises:
            AgentAlreadyExistsError: If agent_id already exists
            
        Example:
            # From adjectives (recommended)
            agent = RnBAgent.create("tutor", adjectives=["organized", "patient"])
            
            # From archetype
            agent = RnBAgent.create("assistant", archetype="helpful_assistant")
            
            # From traits with initial mood
            agent = RnBAgent.create(
                "analyst",
                traits={Trait.CONSCIENTIOUSNESS: 0.8, Trait.OPENNESS: 0.6},
                moods={MoodDimension.ENERGY: 0.5}
            )
        """
        agent = cls(
            agent_id=agent_id,
            config=config,
            _personality_store=_personality_store,
            _memory_store=_memory_store,
            _operator_registry=_operator_registry,
            _llm_client=_llm_client,
        )
        
        # Check agent doesn't exist
        if agent._store.get_state(agent_id) is not None:
            raise AgentAlreadyExistsError(agent_id)
        
        # Create personality state based on input method
        if adjectives:
            state = agent._factory.from_adjectives(agent_id, adjectives)
        elif archetype:
            state = agent._factory.create_from_archetype(agent_id, archetype)
        elif traits:
            state = agent._factory.from_traits(agent_id, traits)
        else:
            # Neutral personality
            state = PersonalityState(agent_id=agent_id)
        
        # Apply initial moods/affects if provided
        if moods:
            for mood, value in moods.items():
                state.moods[mood] = value
        if affects:
            for affect, value in affects.items():
                state.affects[affect] = value
        
        # Persist state
        agent._store.set_state(state)
        
        logger.info(f"Created agent '{agent_id}' with {len(adjectives or [])} adjectives")
        return agent
    
    @classmethod
    def load(
        cls,
        agent_id: str,
        config: Optional[RnBConfig] = None,
        # Dependency injection
        _personality_store: Optional[PersonalityStateStore] = None,
        _memory_store: Optional[MemoryStore] = None,
        _operator_registry: Optional[OperatorRegistry] = None,
        _llm_client: Optional[LLMClient] = None,
    ) -> "RnBAgent":
        """
        Load an existing agent from storage.
        
        Args:
            agent_id: Identifier of existing agent
            config: Configuration (uses defaults if None)
            _personality_store: Injected store (testing)
            _memory_store: Injected memory (testing)
            _operator_registry: Injected registry (testing)
            _llm_client: Injected LLM (testing)
            
        Returns:
            RnBAgent instance with loaded state
            
        Raises:
            AgentNotFoundError: If agent doesn't exist
        """
        agent = cls(
            agent_id=agent_id,
            config=config,
            _personality_store=_personality_store,
            _memory_store=_memory_store,
            _operator_registry=_operator_registry,
            _llm_client=_llm_client,
        )
        
        # Verify agent exists
        if agent._store.get_state(agent_id) is None:
            raise AgentNotFoundError(agent_id)
        
        logger.info(f"Loaded agent '{agent_id}'")
        return agent
    
    @classmethod
    def create_or_load(
        cls,
        agent_id: str,
        adjectives: Optional[list[str]] = None,
        traits: Optional[dict[Trait, float]] = None,
        archetype: Optional[str] = None,
        config: Optional[RnBConfig] = None,
    ) -> "RnBAgent":
        """
        Create agent if it doesn't exist, otherwise load existing.
        
        Useful for scripts that may be re-run.
        
        Args:
            agent_id: Agent identifier
            adjectives: Personality adjectives (for creation)
            traits: Trait values (for creation)
            archetype: Archetype name (for creation)
            config: Configuration
            
        Returns:
            RnBAgent instance (created or loaded)
        """
        try:
            return cls.load(agent_id, config=config)
        except AgentNotFoundError:
            return cls.create(
                agent_id,
                adjectives=adjectives,
                traits=traits,
                archetype=archetype,
                config=config,
            )
    
    # ==========================================================================
    # Core Interaction
    # ==========================================================================
    
    def respond(
        self,
        user_input: str,
        system_prompt: Optional[str] = None,
        include_memory: bool = True,
        save_to_session: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate a personality-consistent response to user input.
        
        This is the main interaction method. It:
        1. Retrieves relevant memories (if enabled)
        2. Gets current personality state
        3. Applies influence operators to modify the prompt
        4. Queries the LLM
        5. Optionally saves interaction to session memory
        
        Args:
            user_input: User's message/question
            system_prompt: Optional system prompt (added before personality context)
            include_memory: If True, retrieve and include relevant memories
            save_to_session: If True, save interaction to M.S (session memory)
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            
        Returns:
            Agent's response string
            
        Example:
            response = agent.respond("Explain how recursion works")
            
            # With custom parameters
            response = agent.respond(
                "Write a haiku about programming",
                temperature=0.9,
                save_to_session=False
            )
        """
        # Get current personality state
        state = self.state
        
        # Build prompt with memory context
        prompt = user_input
        if include_memory:
            memory_context = self._get_memory_context(user_input)
            if memory_context:
                prompt = f"{user_input}\n\nRelevant context:\n{memory_context}"
        
        # Apply personality-driven influence operators
        context = InfluenceContext.from_personality(state)
        behavioral_prompt = self._registry.apply_all(prompt, context)
        
        # Query LLM
        response = self._llm.query(
            prompt=behavioral_prompt,
            system_prompt=system_prompt,
            temperature=temperature or self.config.llm.temperature,
            max_tokens=max_tokens or self.config.llm.max_tokens,
        )
        
        # Save to session memory
        if save_to_session:
            self._memory.add_session_memory(
                agent_id=self.agent_id,
                content=f"User: {user_input}\nAgent: {response}",
                metadata={"turn": state.interaction_count + 1}
            )
        
        # Increment interaction count
        state.interaction_count += 1
        self._store.set_state(state)
        
        return response
    
    def respond_raw(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Query LLM without personality influence or memory.
        
        Useful for comparison experiments (baseline) or when
        personality influence is not desired.
        
        Args:
            prompt: Raw prompt to send to LLM
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum response tokens
            
        Returns:
            LLM response string
        """
        return self._llm.query(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature or self.config.llm.temperature,
            max_tokens=max_tokens or self.config.llm.max_tokens,
        )
    
    # ==========================================================================
    # Personality Access
    # ==========================================================================
    
    @property
    def state(self) -> PersonalityState:
        """
        Get current personality state.
        
        Returns:
            PersonalityState object with current values
            
        Raises:
            AgentNotFoundError: If agent state not found
        """
        state = self._store.get_state(self.agent_id)
        if state is None:
            raise AgentNotFoundError(self.agent_id)
        return state
    
    def get_trait(self, trait: Trait) -> float:
        """
        Get single trait value.
        
        Args:
            trait: FFM trait to retrieve
            
        Returns:
            Trait value in range [-1, 1]
        """
        return self.state.get_trait(trait)
    
    def get_mood(self, mood: MoodDimension) -> float:
        """
        Get current mood value.
        
        Args:
            mood: Mood dimension to retrieve
            
        Returns:
            Mood value in range [-1, 1]
        """
        return self.state.moods[mood]
    
    def get_affect(self, affect: AffectDimension) -> float:
        """
        Get current affect value.
        
        Args:
            affect: Affect dimension to retrieve
            
        Returns:
            Affect value in range [-1, 1]
        """
        return self.state.affects[affect]
    
    def update_mood(self, **kwargs: float) -> None:
        """
        Update mood values (relative adjustment).
        
        Mood values are clamped to [-1, 1] range.
        
        Args:
            **kwargs: Mood dimension names and delta values
                      e.g., energy=-0.1, happiness=0.2
                      
        Example:
            # Fatigue after interaction
            agent.update_mood(energy=-0.1)
            
            # Multiple updates
            agent.update_mood(energy=-0.1, happiness=0.1)
        """
        state = self.state
        for key, delta in kwargs.items():
            try:
                mood = MoodDimension(key)
                new_value = max(-1.0, min(1.0, state.moods[mood] + delta))
                state.moods[mood] = new_value
            except ValueError:
                logger.warning(f"Unknown mood dimension: {key}")
        self._store.set_state(state)
    
    def set_mood(self, **kwargs: float) -> None:
        """
        Set mood values (absolute).
        
        Args:
            **kwargs: Mood dimension names and values
                      e.g., energy=0.5, happiness=-0.2
        """
        state = self.state
        for key, value in kwargs.items():
            try:
                mood = MoodDimension(key)
                state.moods[mood] = max(-1.0, min(1.0, value))
            except ValueError:
                logger.warning(f"Unknown mood dimension: {key}")
        self._store.set_state(state)
    
    def update_affect(self, **kwargs: float) -> None:
        """
        Update affect values (relative adjustment).
        
        Args:
            **kwargs: Affect dimension names and delta values
                      e.g., cooperation=0.1, trust=-0.05
        """
        state = self.state
        for key, delta in kwargs.items():
            try:
                affect = AffectDimension(key)
                new_value = max(-1.0, min(1.0, state.affects[affect] + delta))
                state.affects[affect] = new_value
            except ValueError:
                logger.warning(f"Unknown affect dimension: {key}")
        self._store.set_state(state)
    
    # ==========================================================================
    # Memory Access
    # ==========================================================================
    
    def add_user_memory(self, content: str, **metadata) -> None:
        """
        Add memory about the user (M.U).
        
        Args:
            content: Memory content
            **metadata: Additional metadata
        """
        self._memory.add_user_memory(self.agent_id, content, metadata or None)
    
    def add_task_memory(self, content: str, **metadata) -> None:
        """
        Add task-related memory (M.T).
        
        Args:
            content: Memory content
            **metadata: Additional metadata (e.g., task_id, status)
        """
        self._memory.add_task_memory(self.agent_id, content, metadata or None)
    
    def search_memories(
        self,
        query: str,
        memory_type: Optional[MemoryType] = None,
        n_results: int = 5
    ) -> list[dict]:
        """
        Search memories semantically.
        
        Args:
            query: Search query
            memory_type: Optional filter (USER, SESSION, TASK)
            n_results: Number of results
            
        Returns:
            List of matching memory dicts
        """
        return self._memory.search_memories(
            self.agent_id, query, memory_type, n_results
        )
    
    # ==========================================================================
    # Lifecycle
    # ==========================================================================
    
    def delete(self) -> None:
        """
        Delete this agent and all associated data.
        
        Removes:
        - Personality state from Redis
        - All memories from ChromaDB
        
        After calling delete(), this agent instance should not be used.
        """
        self._manager.delete_agent(self.agent_id)
        self._memory.clear_memories(self.agent_id)
        logger.info(f"Deleted agent '{self.agent_id}'")
    
    def reset_moods(self) -> None:
        """Reset all moods to neutral (0.0)."""
        state = self.state
        for mood in MoodDimension:
            state.moods[mood] = 0.0
        self._store.set_state(state)
    
    def reset_affects(self) -> None:
        """Reset all affects to neutral (0.0)."""
        state = self.state
        for affect in AffectDimension:
            state.affects[affect] = 0.0
        self._store.set_state(state)
    
    # ==========================================================================
    # Component Access (for advanced usage)
    # ==========================================================================
    
    @property
    def personality_store(self) -> PersonalityStateStore:
        """Access underlying personality store."""
        return self._store
    
    @property
    def memory_store(self) -> MemoryStore:
        """Access underlying memory store."""
        return self._memory
    
    @property
    def operator_registry(self) -> OperatorRegistry:
        """Access underlying operator registry."""
        return self._registry
    
    @property
    def llm_client(self) -> LLMClient:
        """Access underlying LLM client."""
        return self._llm
    
    # ==========================================================================
    # Internal Methods
    # ==========================================================================
    
    def _create_personality_store(self) -> PersonalityStateStore:
        """Create personality store from config."""
        backend = RedisBackend(
            host=self.config.redis.host,
            port=self.config.redis.port,
            db=self.config.redis.db,
        )
        return PersonalityStateStore(backend)
    
    def _create_memory_store(self) -> MemoryStore:
        """Create memory store from config."""
        return MemoryStore(
            persist_directory=self.config.chroma.persist_directory
        )
    
    def _create_llm_client(self) -> LLMClient:
        """Create LLM client from config."""
        provider_map = {
            "local": ModelProvider.LOCAL,
            "openai": ModelProvider.OPENAI,
            "anthropic": ModelProvider.ANTHROPIC,
        }
        provider = provider_map.get(self.config.llm.provider, ModelProvider.LOCAL)
        
        return LLMClient(
            provider=provider,
            model_name=self.config.llm.model,
            api_key=self.config.get_api_key_for_provider(),
            base_url=self.config.llm.base_url,
            timeout=self.config.llm.timeout,
        )
    
    def _create_operator_registry(self) -> OperatorRegistry:
        """Create and populate operator registry based on config mode."""
        registry = OperatorRegistry()
        mode = self.config.operators.mode
        
        if mode == "none":
            # No operators - baseline mode
            return registry
        
        if mode in ("gloss", "hybrid"):
            # Gloss-based operators
            try:
                gloss_op = GlossBasedInfluence.from_default_resources(
                    threshold=self.config.operators.gloss_threshold,
                    style=self.config.operators.gloss_style,
                    max_glosses=self.config.operators.max_glosses,
                )
                registry.register(gloss_op)
            except Exception as e:
                logger.warning(f"Failed to create gloss operator: {e}")
        
        if mode in ("hardcoded", "hybrid"):
            # Hardcoded operators (legacy/comparison)
            registry.register(StructureInfluence())
            registry.register(DetailOrientedInfluence())
            registry.register(EnthusiasmInfluence())
            registry.register(CooperationVerbosityInfluence())
            registry.register(CooperationHelpfulnessInfluence())
            registry.register(EnergyLengthInfluence())
            registry.register(HappinessToneInfluence())
        
        return registry
    
    def _get_memory_context(self, query: str, n_results: int = 3) -> str:
        """
        Retrieve relevant memory context for query.
        
        Args:
            query: User query to find relevant memories for
            n_results: Number of memories to retrieve
            
        Returns:
            Formatted memory context string (empty if no memories)
        """
        memories = self._memory.search_memories(
            self.agent_id, query, n_results=n_results
        )
        if not memories:
            return ""
        
        return "\n".join(f"- {m['content']}" for m in memories)
    
    def __repr__(self) -> str:
        return f"RnBAgent(id='{self.agent_id}', config={self.config})"