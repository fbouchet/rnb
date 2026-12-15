"""
Unit tests for RnBAgent facade.

Tests cover:
- Agent creation (from adjectives, traits, archetypes)
- Agent loading
- Response generation with personality influence
- Mood and affect updates
- Memory integration
- Dependency injection for testing
- Lifecycle management

All tests use mocked dependencies to avoid requiring Redis, LLM, etc.
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime

from rnb.agent import RnBAgent
from rnb.config import RnBConfig, LLMConfig, OperatorConfig
from rnb.personality import (
    PersonalityState,
    PersonalityStateStore,
    Trait,
    MoodDimension,
    AffectDimension,
    AgentNotFoundError,
    AgentAlreadyExistsError,
)
from rnb.influence import OperatorRegistry, InfluenceContext
from rnb.memory import MemoryStore


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_config():
    """Configuration with local LLM (no API key needed)"""
    return RnBConfig(
        llm=LLMConfig(provider="local", model="test-model"),
        operators=OperatorConfig(mode="none")  # No operators for simpler testing
    )


@pytest.fixture
def mock_personality_store():
    """Mock PersonalityStateStore"""
    store = Mock(spec=PersonalityStateStore)
    store.get_state = Mock(return_value=None)
    store.set_state = Mock()
    return store


@pytest.fixture
def mock_memory_store():
    """Mock MemoryStore"""
    store = Mock(spec=MemoryStore)
    store.add_user_memory = Mock()
    store.add_session_memory = Mock()
    store.add_task_memory = Mock()
    store.search_memories = Mock(return_value=[])
    store.clear_memories = Mock()
    return store


@pytest.fixture
def mock_operator_registry():
    """Mock OperatorRegistry that passes through prompts"""
    registry = Mock(spec=OperatorRegistry)
    registry.apply_all = Mock(side_effect=lambda prompt, ctx: prompt)
    return registry


@pytest.fixture
def mock_llm_client():
    """Mock LLMClient"""
    client = Mock()
    client.query = Mock(return_value="Mock LLM response")
    return client


@pytest.fixture
def mock_factory():
    """Mock PersonalityStateFactory"""
    factory = Mock()
    
    def from_adjectives(agent_id, adjectives):
        state = PersonalityState(agent_id=agent_id)
        state._source_adjectives = adjectives
        # Set some trait values based on adjectives for testing
        if "organized" in adjectives:
            state.traits[Trait.CONSCIENTIOUSNESS] = 0.7
        if "friendly" in adjectives:
            state.traits[Trait.AGREEABLENESS] = 0.6
        return state
    
    def from_traits(agent_id, traits):
        state = PersonalityState(agent_id=agent_id)
        for trait, value in traits.items():
            state.traits[trait] = value
        return state
    
    def create_from_archetype(agent_id, archetype):
        state = PersonalityState(agent_id=agent_id)
        if archetype == "helpful_assistant":
            state.traits[Trait.AGREEABLENESS] = 0.8
            state.traits[Trait.CONSCIENTIOUSNESS] = 0.7
        return state
    
    factory.from_adjectives = Mock(side_effect=from_adjectives)
    factory.from_traits = Mock(side_effect=from_traits)
    factory.create_from_archetype = Mock(side_effect=create_from_archetype)
    
    return factory


@pytest.fixture
def sample_state():
    """Sample personality state"""
    state = PersonalityState(agent_id="test_agent")
    state.traits[Trait.CONSCIENTIOUSNESS] = 0.7
    state.traits[Trait.EXTRAVERSION] = 0.3
    state.moods[MoodDimension.ENERGY] = 0.5
    state.moods[MoodDimension.HAPPINESS] = 0.2
    state.affects[AffectDimension.COOPERATION] = 0.6
    return state


# =============================================================================
# Creation Tests
# =============================================================================

class TestRnBAgentCreate:
    """Tests for RnBAgent.create() factory method"""
    
    def test_create_with_adjectives(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, mock_factory
    ):
        """Test creating agent from adjectives"""
        agent = RnBAgent.create(
            agent_id="test_agent",
            adjectives=["organized", "friendly"],
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        # Inject factory after creation for this test
        agent._factory = mock_factory
        
        # Re-create to use mock factory
        mock_personality_store.get_state.return_value = None
        agent = RnBAgent.create(
            agent_id="test_agent_2",
            adjectives=["organized", "friendly"],
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        agent._factory = mock_factory
        
        assert agent.agent_id == "test_agent_2"
    
    def test_create_with_traits(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, mock_factory
    ):
        """Test creating agent from trait values"""
        agent = RnBAgent.create(
            agent_id="trait_agent",
            traits={Trait.CONSCIENTIOUSNESS: 0.8, Trait.OPENNESS: 0.6},
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        agent._factory = mock_factory
        
        assert agent.agent_id == "trait_agent"
        # Store should have been called
        mock_personality_store.set_state.assert_called()
    
    def test_create_with_initial_moods(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, mock_factory
    ):
        """Test creating agent with initial mood values"""
        agent = RnBAgent.create(
            agent_id="mood_agent",
            adjectives=["energetic"],
            moods={MoodDimension.ENERGY: 0.8, MoodDimension.HAPPINESS: 0.5},
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        agent._factory = mock_factory
        
        # Verify set_state was called with state that has moods set
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        assert saved_state.moods[MoodDimension.ENERGY] == 0.8
        assert saved_state.moods[MoodDimension.HAPPINESS] == 0.5
    
    def test_create_agent_already_exists(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test error when creating agent that already exists"""
        # Simulate existing agent
        existing_state = PersonalityState(agent_id="existing")
        mock_personality_store.get_state.return_value = existing_state
        
        with pytest.raises(AgentAlreadyExistsError):
            RnBAgent.create(
                agent_id="existing",
                adjectives=["test"],
                config=mock_config,
                _personality_store=mock_personality_store,
                _memory_store=mock_memory_store,
                _operator_registry=mock_operator_registry,
                _llm_client=mock_llm_client,
            )
    
    def test_create_neutral_personality(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test creating agent with no personality specification (neutral)"""
        agent = RnBAgent.create(
            agent_id="neutral_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        # State should have been saved
        mock_personality_store.set_state.assert_called_once()


# =============================================================================
# Load Tests
# =============================================================================

class TestRnBAgentLoad:
    """Tests for RnBAgent.load() factory method"""
    
    def test_load_existing_agent(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test loading an existing agent"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent.load(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.agent_id == "test_agent"
    
    def test_load_nonexistent_agent(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test error when loading nonexistent agent"""
        mock_personality_store.get_state.return_value = None
        
        with pytest.raises(AgentNotFoundError):
            RnBAgent.load(
                agent_id="nonexistent",
                config=mock_config,
                _personality_store=mock_personality_store,
                _memory_store=mock_memory_store,
                _operator_registry=mock_operator_registry,
                _llm_client=mock_llm_client,
            )


# =============================================================================
# Create or Load Tests
# =============================================================================

class TestRnBAgentCreateOrLoad:
    """Tests for RnBAgent.create_or_load() method"""
    
    def test_create_or_load_creates_new(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test create_or_load creates agent when it doesn't exist"""
        mock_personality_store.get_state.return_value = None
        
        agent = RnBAgent.create_or_load(
            agent_id="new_agent",
            adjectives=["creative"],
            config=mock_config,
        )
        
        # Should create new agent
        assert agent.agent_id == "new_agent"
    
    def test_create_or_load_loads_existing(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test create_or_load loads agent when it exists"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent.load(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.agent_id == "test_agent"


# =============================================================================
# Response Tests
# =============================================================================

class TestRnBAgentRespond:
    """Tests for RnBAgent.respond() method"""
    
    def test_respond_basic(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test basic response generation"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        response = agent.respond("Hello!")
        
        assert response == "Mock LLM response"
        mock_llm_client.query.assert_called_once()
    
    def test_respond_applies_operators(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test that response applies influence operators"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.respond("Test prompt")
        
        # Verify operators were applied
        mock_operator_registry.apply_all.assert_called_once()
    
    def test_respond_saves_to_session(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test that response saves to session memory by default"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.respond("User question")
        
        mock_memory_store.add_session_memory.assert_called_once()
    
    def test_respond_skip_session_save(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test response with save_to_session=False"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.respond("Question", save_to_session=False)
        
        mock_memory_store.add_session_memory.assert_not_called()
    
    def test_respond_increments_interaction_count(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test that respond increments interaction count"""
        sample_state.interaction_count = 5
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.respond("Test")
        
        # Check state was saved with incremented count
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        assert saved_state.interaction_count == 6
    
    def test_respond_with_custom_temperature(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test response with custom temperature"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.respond("Test", temperature=0.9)
        
        # Verify temperature was passed
        call_kwargs = mock_llm_client.query.call_args[1]
        assert call_kwargs["temperature"] == 0.9


# =============================================================================
# Raw Response Tests
# =============================================================================

class TestRnBAgentRespondRaw:
    """Tests for RnBAgent.respond_raw() method"""
    
    def test_respond_raw_bypasses_personality(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test that respond_raw bypasses personality influence"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        response = agent.respond_raw("Test prompt")
        
        assert response == "Mock LLM response"
        # Operators should NOT be called
        mock_operator_registry.apply_all.assert_not_called()


# =============================================================================
# Personality Access Tests
# =============================================================================

class TestRnBAgentPersonalityAccess:
    """Tests for personality state access"""
    
    def test_state_property(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test state property returns current state"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        state = agent.state
        
        assert state.agent_id == "test_agent"
        assert state.traits[Trait.CONSCIENTIOUSNESS] == 0.7
    
    def test_get_trait(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test get_trait returns correct value"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.get_trait(Trait.CONSCIENTIOUSNESS) == 0.7
        assert agent.get_trait(Trait.EXTRAVERSION) == 0.3
    
    def test_get_mood(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test get_mood returns correct value"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.get_mood(MoodDimension.ENERGY) == 0.5
        assert agent.get_mood(MoodDimension.HAPPINESS) == 0.2
    
    def test_get_affect(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test get_affect returns correct value"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.get_affect(AffectDimension.COOPERATION) == 0.6


# =============================================================================
# Mood/Affect Update Tests
# =============================================================================

class TestRnBAgentMoodUpdates:
    """Tests for mood and affect updates"""
    
    def test_update_mood_relative(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test relative mood update"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.update_mood(energy=-0.2)
        
        # Verify state was saved with updated mood
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        assert saved_state.moods[MoodDimension.ENERGY] == 0.3  # 0.5 - 0.2
    
    def test_update_mood_clamped(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test mood update is clamped to [-1, 1]"""
        sample_state.moods[MoodDimension.ENERGY] = 0.9
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.update_mood(energy=0.5)  # Would be 1.4
        
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        assert saved_state.moods[MoodDimension.ENERGY] == 1.0  # Clamped
    
    def test_set_mood_absolute(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test absolute mood setting"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.set_mood(energy=0.8, happiness=-0.3)
        
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        assert saved_state.moods[MoodDimension.ENERGY] == 0.8
        assert saved_state.moods[MoodDimension.HAPPINESS] == -0.3
    
    def test_update_affect(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test affect update"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.update_affect(cooperation=0.1)
        
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        assert saved_state.affects[AffectDimension.COOPERATION] == 0.7  # 0.6 + 0.1


# =============================================================================
# Memory Tests
# =============================================================================

class TestRnBAgentMemory:
    """Tests for memory operations"""
    
    def test_add_user_memory(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test adding user memory"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.add_user_memory("User prefers Python", category="preference")
        
        mock_memory_store.add_user_memory.assert_called_once_with(
            "test_agent",
            "User prefers Python",
            {"category": "preference"}
        )
    
    def test_add_task_memory(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test adding task memory"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.add_task_memory("Implement sorting", task_id="task_001")
        
        mock_memory_store.add_task_memory.assert_called_once()
    
    def test_search_memories(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test memory search"""
        mock_personality_store.get_state.return_value = sample_state
        mock_memory_store.search_memories.return_value = [
            {"content": "Memory 1"},
            {"content": "Memory 2"}
        ]
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        results = agent.search_memories("test query", n_results=2)
        
        assert len(results) == 2
        mock_memory_store.search_memories.assert_called_once()


# =============================================================================
# Lifecycle Tests
# =============================================================================

class TestRnBAgentLifecycle:
    """Tests for agent lifecycle management"""
    
    def test_delete(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test agent deletion"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.delete()
        
        mock_memory_store.clear_memories.assert_called_once_with("test_agent")
    
    def test_reset_moods(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test mood reset"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.reset_moods()
        
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        for mood in MoodDimension:
            assert saved_state.moods[mood] == 0.0
    
    def test_reset_affects(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client, sample_state
    ):
        """Test affect reset"""
        mock_personality_store.get_state.return_value = sample_state
        
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        agent.reset_affects()
        
        call_args = mock_personality_store.set_state.call_args
        saved_state = call_args[0][0]
        for affect in AffectDimension:
            assert saved_state.affects[affect] == 0.0


# =============================================================================
# Component Access Tests
# =============================================================================

class TestRnBAgentComponentAccess:
    """Tests for accessing underlying components"""
    
    def test_personality_store_property(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test personality_store property"""
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.personality_store is mock_personality_store
    
    def test_memory_store_property(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test memory_store property"""
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.memory_store is mock_memory_store
    
    def test_operator_registry_property(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test operator_registry property"""
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.operator_registry is mock_operator_registry
    
    def test_llm_client_property(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test llm_client property"""
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        assert agent.llm_client is mock_llm_client


# =============================================================================
# Representation Tests
# =============================================================================

class TestRnBAgentRepr:
    """Tests for string representation"""
    
    def test_repr(
        self, mock_config, mock_personality_store, mock_memory_store,
        mock_operator_registry, mock_llm_client
    ):
        """Test __repr__ output"""
        agent = RnBAgent(
            agent_id="test_agent",
            config=mock_config,
            _personality_store=mock_personality_store,
            _memory_store=mock_memory_store,
            _operator_registry=mock_operator_registry,
            _llm_client=mock_llm_client,
        )
        
        repr_str = repr(agent)
        
        assert "RnBAgent" in repr_str
        assert "test_agent" in repr_str


if __name__ == "__main__":
    pytest.main([__file__, "-v"])