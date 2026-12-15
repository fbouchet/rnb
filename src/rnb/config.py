"""
RnB Configuration Management

Provides centralized configuration for all RnB components:
- Redis connection settings (personality state storage)
- ChromaDB settings (memory storage)
- LLM provider configuration
- Operator system settings
- Resource paths

Configuration is loaded from YAML files with environment variable overrides
for sensitive values (API keys).

Usage:
    # Load from YAML file
    config = RnBConfig.from_yaml("config/rnb_config.yaml")
    
    # Load from default location
    config = RnBConfig.from_default()
    
    # Create with explicit values (for testing)
    config = RnBConfig(
        redis=RedisConfig(host="localhost", port=6379),
        llm=LLMConfig(provider="local", model="llama3.2:3b")
    )

Environment Variables (override YAML values):
    OPENAI_API_KEY      - OpenAI API key (never store in YAML)
    ANTHROPIC_API_KEY   - Anthropic API key (never store in YAML)
    RNB_REDIS_HOST      - Override Redis host
    RNB_REDIS_PORT      - Override Redis port
    RNB_LLM_PROVIDER    - Override LLM provider
    RNB_LLM_MODEL       - Override LLM model

Reference: Designed to support RnB framework deployment in various environments
while keeping configuration explicit and version-controllable.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Literal

import yaml

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration Data Classes
# =============================================================================

@dataclass
class RedisConfig:
    """
    Redis connection settings for personality state storage (M.A).
    
    Redis stores the symbolic personality state (traits, moods, affects, schemes)
    for each agent. Fast key-value access enables real-time state updates.
    
    Attributes:
        host: Redis server hostname
        port: Redis server port (default: 6379)
        db: Redis database number 0-15 (default: 0)
        password: Optional Redis password (prefer env var REDIS_PASSWORD)
    """
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None


@dataclass
class ChromaConfig:
    """
    ChromaDB settings for semantic memory storage (M.U, M.S, M.T).
    
    ChromaDB stores vector embeddings for semantic search over memories.
    Persistence directory should be writable and have sufficient space.
    
    Attributes:
        persist_directory: Path for ChromaDB data persistence
        collection_prefix: Prefix for agent-specific collections
    """
    persist_directory: str = "./data/chroma"
    collection_prefix: str = "rnb"


@dataclass
class LLMConfig:
    """
    LLM provider configuration.
    
    Supports three providers:
    - "local": Ollama or other OpenAI-compatible local servers
    - "openai": OpenAI API (requires OPENAI_API_KEY)
    - "anthropic": Anthropic API (requires ANTHROPIC_API_KEY)
    
    API keys are ALWAYS read from environment variables, never from YAML.
    
    Attributes:
        provider: One of "local", "openai", "anthropic"
        model: Model identifier (e.g., "llama3.2:3b", "gpt-4", "claude-3-5-sonnet-20241022")
        base_url: Custom base URL (mainly for local provider, default: Ollama URL)
        timeout: Request timeout in seconds
        temperature: Default sampling temperature (0.0-2.0)
        max_tokens: Default maximum tokens in response
    """
    provider: Literal["local", "openai", "anthropic"] = "local"
    model: str = "llama3.2:3b"
    base_url: Optional[str] = None
    timeout: float = 60.0
    temperature: float = 0.7
    max_tokens: int = 1000


@dataclass
class OperatorConfig:
    """
    Influence operator system settings.
    
    Controls how behavioral modifications are applied to prompts.
    
    Attributes:
        mode: Operator mode selection
            - "gloss": Use gloss-based operators (psychologically-grounded, recommended)
            - "hardcoded": Use hardcoded trait operators (legacy, for comparison)
            - "hybrid": Use both (gloss first, then hardcoded)
            - "none": No operators (baseline, personality has no effect)
        gloss_threshold: Minimum scheme intensity to activate gloss retrieval (0.0-1.0)
        gloss_style: Context generation style for gloss operators
            - "descriptive": "You tend to be..."
            - "prescriptive": "Be..."
            - "concise": Keywords only
            - "narrative": Woven sentences
        max_glosses: Maximum number of glosses to include in behavioral context
    """
    mode: Literal["gloss", "hardcoded", "hybrid", "none"] = "gloss"
    gloss_threshold: float = 0.3
    gloss_style: Literal["descriptive", "prescriptive", "concise", "narrative"] = "descriptive"
    max_glosses: int = 6


@dataclass
class ResourceConfig:
    """
    Resource file paths.
    
    RnB requires several YAML data files for personality resolution.
    By default, uses bundled resources in the package.
    
    Attributes:
        data_path: Path to resource data directory (contains neopiradj.yaml, schemes.yaml, etc.)
                   If None, uses package default: src/rnb/resources/data/
    """
    data_path: Optional[str] = None
    
    def get_data_path(self) -> Path:
        """
        Get resolved data path.
        
        Returns:
            Path to resource data directory
        """
        if self.data_path:
            return Path(self.data_path)
        # Default: package resources
        return Path(__file__).parent / "resources" / "data"


@dataclass
class RnBConfig:
    """
    Complete RnB framework configuration.
    
    Central configuration object that holds all subsystem settings.
    Load from YAML file or construct programmatically for testing.
    
    Attributes:
        redis: Redis connection settings
        chroma: ChromaDB settings
        llm: LLM provider settings
        operators: Influence operator settings
        resources: Resource file paths
    
    Example:
        # From YAML file
        config = RnBConfig.from_yaml("config/rnb_config.yaml")
        
        # From default location
        config = RnBConfig.from_default()
        
        # Programmatic (testing)
        config = RnBConfig(
            llm=LLMConfig(provider="local", model="llama3.2:3b")
        )
    """
    redis: RedisConfig = field(default_factory=RedisConfig)
    chroma: ChromaConfig = field(default_factory=ChromaConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    operators: OperatorConfig = field(default_factory=OperatorConfig)
    resources: ResourceConfig = field(default_factory=ResourceConfig)
    
    # ==========================================================================
    # Factory Methods
    # ==========================================================================
    
    @classmethod
    def from_yaml(cls, path: str | Path) -> "RnBConfig":
        """
        Load configuration from YAML file.
        
        Environment variables override YAML values for:
        - API keys (OPENAI_API_KEY, ANTHROPIC_API_KEY) - always from env
        - RNB_REDIS_HOST, RNB_REDIS_PORT - optional overrides
        - RNB_LLM_PROVIDER, RNB_LLM_MODEL - optional overrides
        
        Args:
            path: Path to YAML configuration file
            
        Returns:
            Configured RnBConfig instance
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If config file is invalid YAML
        """
        path = Path(path)
        logger.info(f"Loading RnB configuration from {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        
        config = cls._from_dict(data)
        config._apply_env_overrides()
        
        logger.info(f"Configuration loaded: LLM={config.llm.provider}/{config.llm.model}")
        return config
    
    @classmethod
    def from_default(cls) -> "RnBConfig":
        """
        Load configuration from default location.
        
        Searches for config file in order:
        1. ./config/rnb_config.yaml (project config)
        2. ./rnb_config.yaml (current directory)
        3. Falls back to default values
        
        Returns:
            Configured RnBConfig instance
        """
        search_paths = [
            Path("config/rnb_config.yaml"),
            Path("rnb_config.yaml"),
        ]
        
        for path in search_paths:
            if path.exists():
                return cls.from_yaml(path)
        
        # No config file found - use defaults with env overrides
        logger.info("No config file found, using defaults with environment overrides")
        config = cls()
        config._apply_env_overrides()
        return config
    
    @classmethod
    def _from_dict(cls, data: dict) -> "RnBConfig":
        """
        Create config from dictionary (parsed YAML).
        
        Args:
            data: Configuration dictionary
            
        Returns:
            Configured RnBConfig instance
        """
        redis_data = data.get("redis", {})
        chroma_data = data.get("chroma", {})
        llm_data = data.get("llm", {})
        operators_data = data.get("operators", {})
        resources_data = data.get("resources", {})
        
        return cls(
            redis=RedisConfig(
                host=redis_data.get("host", "localhost"),
                port=redis_data.get("port", 6379),
                db=redis_data.get("db", 0),
                password=redis_data.get("password"),
            ),
            chroma=ChromaConfig(
                persist_directory=chroma_data.get("persist_directory", "./data/chroma"),
                collection_prefix=chroma_data.get("collection_prefix", "rnb"),
            ),
            llm=LLMConfig(
                provider=llm_data.get("provider", "local"),
                model=llm_data.get("model", "llama3.2:3b"),
                base_url=llm_data.get("base_url"),
                timeout=llm_data.get("timeout", 60.0),
                temperature=llm_data.get("temperature", 0.7),
                max_tokens=llm_data.get("max_tokens", 1000),
            ),
            operators=OperatorConfig(
                mode=operators_data.get("mode", "gloss"),
                gloss_threshold=operators_data.get("gloss_threshold", 0.3),
                gloss_style=operators_data.get("gloss_style", "descriptive"),
                max_glosses=operators_data.get("max_glosses", 6),
            ),
            resources=ResourceConfig(
                data_path=resources_data.get("data_path"),
            ),
        )
    
    def _apply_env_overrides(self) -> None:
        """
        Apply environment variable overrides.
        
        Environment variables take precedence over YAML values.
        This is especially important for API keys which should
        NEVER be stored in configuration files.
        """
        # Redis overrides
        if env_host := os.getenv("RNB_REDIS_HOST"):
            self.redis.host = env_host
        if env_port := os.getenv("RNB_REDIS_PORT"):
            self.redis.port = int(env_port)
        if env_password := os.getenv("REDIS_PASSWORD"):
            self.redis.password = env_password
        
        # LLM overrides
        if env_provider := os.getenv("RNB_LLM_PROVIDER"):
            self.llm.provider = env_provider  # type: ignore
        if env_model := os.getenv("RNB_LLM_MODEL"):
            self.llm.model = env_model
        
        # Operator overrides
        if env_mode := os.getenv("RNB_OPERATOR_MODE"):
            self.operators.mode = env_mode  # type: ignore
    
    # ==========================================================================
    # API Key Access
    # ==========================================================================
    
    def get_openai_api_key(self) -> Optional[str]:
        """
        Get OpenAI API key from environment.
        
        API keys are NEVER stored in config files for security.
        
        Returns:
            API key string or None if not set
        """
        return os.getenv("OPENAI_API_KEY")
    
    def get_anthropic_api_key(self) -> Optional[str]:
        """
        Get Anthropic API key from environment.
        
        API keys are NEVER stored in config files for security.
        
        Returns:
            API key string or None if not set
        """
        return os.getenv("ANTHROPIC_API_KEY")
    
    def get_api_key_for_provider(self) -> Optional[str]:
        """
        Get API key for current LLM provider.
        
        Returns:
            API key for configured provider, or None for local provider
        """
        if self.llm.provider == "openai":
            return self.get_openai_api_key()
        elif self.llm.provider == "anthropic":
            return self.get_anthropic_api_key()
        else:
            return None  # Local provider doesn't need API key
    
    # ==========================================================================
    # Validation
    # ==========================================================================
    
    def validate(self) -> list[str]:
        """
        Validate configuration and return list of issues.
        
        Checks:
        - API key presence for non-local providers
        - Valid value ranges
        - Path existence (optional)
        
        Returns:
            List of validation error messages (empty if valid)
        """
        issues = []
        
        # LLM provider requires API key
        if self.llm.provider == "openai" and not self.get_openai_api_key():
            issues.append("OpenAI provider selected but OPENAI_API_KEY not set")
        if self.llm.provider == "anthropic" and not self.get_anthropic_api_key():
            issues.append("Anthropic provider selected but ANTHROPIC_API_KEY not set")
        
        # Value ranges
        if not 0.0 <= self.operators.gloss_threshold <= 1.0:
            issues.append(f"gloss_threshold must be 0.0-1.0, got {self.operators.gloss_threshold}")
        if not 0.0 <= self.llm.temperature <= 2.0:
            issues.append(f"temperature must be 0.0-2.0, got {self.llm.temperature}")
        if self.operators.max_glosses < 1:
            issues.append(f"max_glosses must be >= 1, got {self.operators.max_glosses}")
        
        # Redis port
        if not 1 <= self.redis.port <= 65535:
            issues.append(f"Redis port must be 1-65535, got {self.redis.port}")
        
        return issues
    
    def __repr__(self) -> str:
        return (
            f"RnBConfig(llm={self.llm.provider}/{self.llm.model}, "
            f"operators={self.operators.mode}, "
            f"redis={self.redis.host}:{self.redis.port})"
        )