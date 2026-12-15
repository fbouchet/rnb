#!/usr/bin/env python
"""
Demo: RnBAgent Facade

This script demonstrates the simplified RnBAgent facade API, which provides
a single entry point for creating and interacting with personality-driven
LLM agents.

The facade encapsulates:
- Personality state management (M.A)
- Memory system (M.U, M.S, M.T)
- Influence operators (Behavioral Engine)
- LLM integration

Key features demonstrated:
1. Simple agent creation from adjectives
2. Personality-consistent response generation
3. Dynamic mood/affect updates
4. Memory integration
5. Configuration loading

Run with:
    poetry run python examples/demo_agent_facade.py

Prerequisites:
    - Redis running (docker-compose up -d)
    - Ollama running with llama3.2:3b (ollama pull llama3.2:3b)
"""

from rnb import RnBAgent, RnBConfig, Trait, MoodDimension, AffectDimension
from rnb.logging import configure_logging
from rnb.console import rule, sep, blank, say_user, say_agent, say_system, say_model


def demo_basic_usage():
    """Demonstrate basic agent creation and interaction."""
    rule("1. Basic Usage - Create and Interact")
    
    # Create agent with personality from adjectives
    say_system("Creating agent with adjectives: ['organized', 'friendly', 'thorough']")
    
    agent = RnBAgent.create(
        agent_id="demo_basic",
        adjectives=["organized", "friendly", "thorough"]
    )
    
    # Show personality state
    blank(1)
    say_system("Personality state:")
    for trait in Trait:
        value = agent.get_trait(trait)
        if abs(value) > 0.1:
            say_model(f"  {trait.value}: {value:+.2f}")
    
    # Generate response
    blank(1)
    user_input = "Explain how a stack data structure works"
    say_user(user_input)
    
    response = agent.respond(user_input)
    say_agent(response)
    
    # Cleanup
    agent.delete()


def demo_mood_dynamics():
    """Demonstrate dynamic mood updates."""
    rule("2. Mood Dynamics - Fatigue and Recovery")
    
    agent = RnBAgent.create(
        agent_id="demo_mood",
        adjectives=["energetic", "enthusiastic"],
        moods={MoodDimension.ENERGY: 0.8, MoodDimension.HAPPINESS: 0.6}
    )
    
    say_system("Initial mood state:")
    say_model(f"  Energy: {agent.get_mood(MoodDimension.ENERGY):+.2f}")
    say_model(f"  Happiness: {agent.get_mood(MoodDimension.HAPPINESS):+.2f}")
    
    # Simulate interaction fatigue
    blank(1)
    say_system("Simulating 3 interactions with fatigue...")
    
    for i in range(3):
        response = agent.respond(f"Question {i+1}: Tell me something interesting")
        agent.update_mood(energy=-0.2)  # Fatigue
        say_system(f"  After turn {i+1}: Energy = {agent.get_mood(MoodDimension.ENERGY):+.2f}")
    
    # Recovery
    blank(1)
    say_system("Applying recovery...")
    agent.update_mood(energy=0.3, happiness=0.1)
    say_model(f"  Energy after recovery: {agent.get_mood(MoodDimension.ENERGY):+.2f}")
    
    agent.delete()


def demo_memory_integration():
    """Demonstrate memory system integration."""
    rule("3. Memory Integration - User Preferences")
    
    agent = RnBAgent.create(
        agent_id="demo_memory",
        adjectives=["helpful", "attentive"]
    )
    
    # Add user preferences to memory
    say_system("Adding user preferences to memory...")
    agent.add_user_memory(
        "User prefers Python examples over pseudocode",
        category="preference",
        domain="programming"
    )
    agent.add_user_memory(
        "User is preparing for technical interviews",
        category="context",
        goal="interview_prep"
    )
    
    # Query that should use memory context
    blank(1)
    user_input = "How do I implement a binary search?"
    say_user(user_input)
    
    response = agent.respond(user_input, include_memory=True)
    say_agent(response)
    
    # Show retrieved memories
    blank(1)
    say_system("Memories retrieved for context:")
    memories = agent.search_memories("programming examples", n_results=2)
    for mem in memories:
        say_model(f"  - {mem['content'][:60]}...")
    
    agent.delete()


def demo_configuration():
    """Demonstrate custom configuration."""
    rule("4. Custom Configuration")
    
    say_system("Loading configuration from file...")
    
    # Try to load config (fall back to defaults if file doesn't exist)
    try:
        config = RnBConfig.from_yaml("config/rnb_config.yaml")
        say_system(f"  Loaded: {config}")
    except FileNotFoundError:
        say_system("  Config file not found, using defaults")
        config = RnBConfig.from_default()
    
    # Show configuration
    blank(1)
    say_system("Configuration settings:")
    say_model(f"  LLM: {config.llm.provider}/{config.llm.model}")
    say_model(f"  Operators: {config.operators.mode}")
    say_model(f"  Redis: {config.redis.host}:{config.redis.port}")
    
    # Validate
    issues = config.validate()
    if issues:
        say_system("Validation issues:")
        for issue in issues:
            say_model(f"  ⚠ {issue}")
    else:
        say_system("Configuration valid ✓")


def demo_comparison():
    """Demonstrate personality comparison (with vs without influence)."""
    rule("5. Personality Comparison")
    
    # Create agent with high conscientiousness
    agent = RnBAgent.create(
        agent_id="demo_compare",
        traits={
            Trait.CONSCIENTIOUSNESS: 0.9,
            Trait.OPENNESS: 0.3
        }
    )
    
    prompt = "Explain what machine learning is"
    
    # With personality influence
    say_system("Response WITH personality influence:")
    say_system("  (High conscientiousness → structured, thorough)")
    say_user(prompt)
    response_with = agent.respond(prompt)
    say_agent(f"{response_with[:300]}...")
    
    # Without personality influence (raw)
    blank(1)
    say_system("Response WITHOUT personality influence (raw baseline):")
    say_user(prompt)
    response_raw = agent.respond_raw(prompt)
    say_agent(f"{response_raw[:300]}...")
    
    # Compare
    blank(1)
    say_system("Comparison:")
    say_model(f"  With influence: {len(response_with)} chars")
    say_model(f"  Without influence: {len(response_raw)} chars")
    
    agent.delete()


def demo_create_or_load():
    """Demonstrate create_or_load for idempotent scripts."""
    rule("6. Create or Load (Idempotent)")
    
    agent_id = "demo_persistent"
    
    # First call - creates
    say_system(f"First call to create_or_load('{agent_id}')...")
    agent1 = RnBAgent.create_or_load(
        agent_id,
        adjectives=["patient", "knowledgeable"]
    )
    say_model(f"  Agent exists: {agent1.state.interaction_count} interactions")
    
    # Interact
    agent1.respond("Hello!")
    say_model(f"  After interaction: {agent1.state.interaction_count} interactions")
    
    # Second call - loads existing
    blank(1)
    say_system(f"Second call to create_or_load('{agent_id}')...")
    agent2 = RnBAgent.create_or_load(
        agent_id,
        adjectives=["patient", "knowledgeable"]  # Ignored since agent exists
    )
    say_model(f"  Agent loaded: {agent2.state.interaction_count} interactions (preserved)")
    
    # Cleanup
    agent2.delete()


def main():
    """Run all demos."""
    configure_logging(level="INFO", rich=True)
    
    rule("RnBAgent Facade Demo", width=70)
    blank(1)
    
    try:
        demo_basic_usage()
        blank(2)
        
        demo_mood_dynamics()
        blank(2)
        
        demo_memory_integration()
        blank(2)
        
        demo_configuration()
        blank(2)
        
        demo_comparison()
        blank(2)
        
        demo_create_or_load()
        
    except Exception as e:
        say_system(f"Error: {e}")
        raise
    
    blank(2)
    rule("Demo Complete", width=70)


if __name__ == "__main__":
    main()