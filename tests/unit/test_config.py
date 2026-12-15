"""
Unit tests for RnB configuration management.

Tests cover:
- Configuration dataclass defaults
- YAML loading
- Environment variable overrides
- Validation
- API key handling
"""

import os
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch

from rnb.config import (
    RnBConfig,
    RedisConfig,
    ChromaConfig,
    LLMConfig,
    OperatorConfig,
    ResourceConfig,
)


# =============================================================================
# RedisConfig Tests
# =============================================================================

class TestRedisConfig:
    """Tests for RedisConfig dataclass"""
    
    def test_default_values(self):
        """Test default Redis configuration"""
        config = RedisConfig()
        
        assert config.host == "localhost"
        assert config.port == 6379
        assert config.db == 0
        assert config.password is None
    
    def test_custom_values(self):
        """Test custom Redis configuration"""
        config = RedisConfig(
            host="redis.example.com",
            port=6380,
            db=5,
            password="secret"
        )
        
        assert config.host == "redis.example.com"
        assert config.port == 6380
        assert config.db == 5
        assert config.password == "secret"


# =============================================================================
# ChromaConfig Tests
# =============================================================================

class TestChromaConfig:
    """Tests for ChromaConfig dataclass"""
    
    def test_default_values(self):
        """Test default ChromaDB configuration"""
        config = ChromaConfig()
        
        assert config.persist_directory == "./data/chroma"
        assert config.collection_prefix == "rnb"
    
    def test_custom_values(self):
        """Test custom ChromaDB configuration"""
        config = ChromaConfig(
            persist_directory="/var/data/chroma",
            collection_prefix="myapp"
        )
        
        assert config.persist_directory == "/var/data/chroma"
        assert config.collection_prefix == "myapp"


# =============================================================================
# LLMConfig Tests
# =============================================================================

class TestLLMConfig:
    """Tests for LLMConfig dataclass"""
    
    def test_default_values(self):
        """Test default LLM configuration"""
        config = LLMConfig()
        
        assert config.provider == "local"
        assert config.model == "llama3.2:3b"
        assert config.base_url is None
        assert config.timeout == 60.0
        assert config.temperature == 0.7
        assert config.max_tokens == 1000
    
    def test_openai_config(self):
        """Test OpenAI configuration"""
        config = LLMConfig(
            provider="openai",
            model="gpt-4",
            timeout=120.0
        )
        
        assert config.provider == "openai"
        assert config.model == "gpt-4"
        assert config.timeout == 120.0
    
    def test_anthropic_config(self):
        """Test Anthropic configuration"""
        config = LLMConfig(
            provider="anthropic",
            model="claude-3-5-sonnet-20241022"
        )
        
        assert config.provider == "anthropic"
        assert config.model == "claude-3-5-sonnet-20241022"


# =============================================================================
# OperatorConfig Tests
# =============================================================================

class TestOperatorConfig:
    """Tests for OperatorConfig dataclass"""
    
    def test_default_values(self):
        """Test default operator configuration"""
        config = OperatorConfig()
        
        assert config.mode == "gloss"
        assert config.gloss_threshold == 0.3
        assert config.gloss_style == "descriptive"
        assert config.max_glosses == 6
    
    def test_custom_values(self):
        """Test custom operator configuration"""
        config = OperatorConfig(
            mode="hybrid",
            gloss_threshold=0.5,
            gloss_style="prescriptive",
            max_glosses=10
        )
        
        assert config.mode == "hybrid"
        assert config.gloss_threshold == 0.5
        assert config.gloss_style == "prescriptive"
        assert config.max_glosses == 10
    
    def test_none_mode(self):
        """Test baseline mode with no operators"""
        config = OperatorConfig(mode="none")
        assert config.mode == "none"


# =============================================================================
# ResourceConfig Tests
# =============================================================================

class TestResourceConfig:
    """Tests for ResourceConfig dataclass"""
    
    def test_default_values(self):
        """Test default resource configuration"""
        config = ResourceConfig()
        assert config.data_path is None
    
    def test_get_data_path_default(self):
        """Test get_data_path returns package default when data_path is None"""
        config = ResourceConfig()
        path = config.get_data_path()
        
        assert isinstance(path, Path)
        assert path.name == "data"
        assert "resources" in str(path)
    
    def test_get_data_path_custom(self):
        """Test get_data_path returns custom path when set"""
        config = ResourceConfig(data_path="/custom/path")
        path = config.get_data_path()
        
        assert path == Path("/custom/path")


# =============================================================================
# RnBConfig Tests - Construction
# =============================================================================

class TestRnBConfigConstruction:
    """Tests for RnBConfig construction"""
    
    def test_default_construction(self):
        """Test default configuration"""
        config = RnBConfig()
        
        assert isinstance(config.redis, RedisConfig)
        assert isinstance(config.chroma, ChromaConfig)
        assert isinstance(config.llm, LLMConfig)
        assert isinstance(config.operators, OperatorConfig)
        assert isinstance(config.resources, ResourceConfig)
    
    def test_custom_construction(self):
        """Test configuration with custom components"""
        config = RnBConfig(
            redis=RedisConfig(host="custom-redis"),
            llm=LLMConfig(provider="openai", model="gpt-4")
        )
        
        assert config.redis.host == "custom-redis"
        assert config.llm.provider == "openai"
        # Others should be defaults
        assert config.chroma.persist_directory == "./data/chroma"


# =============================================================================
# RnBConfig Tests - YAML Loading
# =============================================================================

class TestRnBConfigYAML:
    """Tests for YAML configuration loading"""
    
    @pytest.fixture
    def sample_yaml_content(self):
        """Sample YAML configuration"""
        return """
redis:
  host: redis-server
  port: 6380
  db: 2

chroma:
  persist_directory: /data/vectors

llm:
  provider: openai
  model: gpt-4-turbo
  timeout: 120.0
  temperature: 0.5

operators:
  mode: hybrid
  gloss_threshold: 0.4
  max_glosses: 8
"""
    
    @pytest.fixture
    def yaml_file(self, sample_yaml_content):
        """Create temporary YAML file"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(sample_yaml_content)
            yield f.name
        os.unlink(f.name)
    
    def test_from_yaml(self, yaml_file):
        """Test loading configuration from YAML file"""
        config = RnBConfig.from_yaml(yaml_file)
        
        assert config.redis.host == "redis-server"
        assert config.redis.port == 6380
        assert config.redis.db == 2
        assert config.chroma.persist_directory == "/data/vectors"
        assert config.llm.provider == "openai"
        assert config.llm.model == "gpt-4-turbo"
        assert config.llm.timeout == 120.0
        assert config.llm.temperature == 0.5
        assert config.operators.mode == "hybrid"
        assert config.operators.gloss_threshold == 0.4
        assert config.operators.max_glosses == 8
    
    def test_from_yaml_file_not_found(self):
        """Test error when YAML file doesn't exist"""
        with pytest.raises(FileNotFoundError):
            RnBConfig.from_yaml("nonexistent.yaml")
    
    def test_from_yaml_partial(self):
        """Test loading partial YAML (missing sections use defaults)"""
        content = """
llm:
  provider: anthropic
  model: claude-3-5-sonnet-20241022
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(content)
            f.flush()
            
            config = RnBConfig.from_yaml(f.name)
            
            # Specified values
            assert config.llm.provider == "anthropic"
            assert config.llm.model == "claude-3-5-sonnet-20241022"
            
            # Defaults for unspecified
            assert config.redis.host == "localhost"
            assert config.operators.mode == "gloss"
        
        os.unlink(f.name)
    
    def test_from_yaml_empty(self):
        """Test loading empty YAML file (all defaults)"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("")
            f.flush()
            
            config = RnBConfig.from_yaml(f.name)
            
            # All should be defaults
            assert config.redis.host == "localhost"
            assert config.llm.provider == "local"
            assert config.operators.mode == "gloss"
        
        os.unlink(f.name)


# =============================================================================
# RnBConfig Tests - Environment Overrides
# =============================================================================

class TestRnBConfigEnvOverrides:
    """Tests for environment variable overrides"""
    
    def test_redis_host_override(self):
        """Test RNB_REDIS_HOST environment override"""
        with patch.dict(os.environ, {"RNB_REDIS_HOST": "env-redis"}):
            config = RnBConfig()
            config._apply_env_overrides()
            
            assert config.redis.host == "env-redis"
    
    def test_redis_port_override(self):
        """Test RNB_REDIS_PORT environment override"""
        with patch.dict(os.environ, {"RNB_REDIS_PORT": "6380"}):
            config = RnBConfig()
            config._apply_env_overrides()
            
            assert config.redis.port == 6380
    
    def test_llm_provider_override(self):
        """Test RNB_LLM_PROVIDER environment override"""
        with patch.dict(os.environ, {"RNB_LLM_PROVIDER": "anthropic"}):
            config = RnBConfig()
            config._apply_env_overrides()
            
            assert config.llm.provider == "anthropic"
    
    def test_llm_model_override(self):
        """Test RNB_LLM_MODEL environment override"""
        with patch.dict(os.environ, {"RNB_LLM_MODEL": "gpt-4"}):
            config = RnBConfig()
            config._apply_env_overrides()
            
            assert config.llm.model == "gpt-4"
    
    def test_operator_mode_override(self):
        """Test RNB_OPERATOR_MODE environment override"""
        with patch.dict(os.environ, {"RNB_OPERATOR_MODE": "none"}):
            config = RnBConfig()
            config._apply_env_overrides()
            
            assert config.operators.mode == "none"
    
    def test_multiple_overrides(self):
        """Test multiple environment overrides at once"""
        env_vars = {
            "RNB_REDIS_HOST": "prod-redis",
            "RNB_LLM_PROVIDER": "openai",
            "RNB_LLM_MODEL": "gpt-4-turbo"
        }
        with patch.dict(os.environ, env_vars):
            config = RnBConfig()
            config._apply_env_overrides()
            
            assert config.redis.host == "prod-redis"
            assert config.llm.provider == "openai"
            assert config.llm.model == "gpt-4-turbo"
    
    def test_from_default_applies_env_overrides(self):
        """Test that from_default() applies environment overrides"""
        with patch.dict(os.environ, {"RNB_LLM_MODEL": "test-model"}):
            config = RnBConfig.from_default()
            
            assert config.llm.model == "test-model"


# =============================================================================
# RnBConfig Tests - API Keys
# =============================================================================

class TestRnBConfigAPIKeys:
    """Tests for API key handling"""
    
    def test_get_openai_api_key(self):
        """Test retrieving OpenAI API key from environment"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}):
            config = RnBConfig()
            
            assert config.get_openai_api_key() == "sk-test-key"
    
    def test_get_openai_api_key_not_set(self):
        """Test OpenAI API key when not set"""
        with patch.dict(os.environ, {}, clear=True):
            # Ensure OPENAI_API_KEY is not set
            os.environ.pop("OPENAI_API_KEY", None)
            config = RnBConfig()
            
            assert config.get_openai_api_key() is None
    
    def test_get_anthropic_api_key(self):
        """Test retrieving Anthropic API key from environment"""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test"}):
            config = RnBConfig()
            
            assert config.get_anthropic_api_key() == "sk-ant-test"
    
    def test_get_api_key_for_provider_openai(self):
        """Test get_api_key_for_provider with OpenAI"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-openai"}):
            config = RnBConfig(llm=LLMConfig(provider="openai"))
            
            assert config.get_api_key_for_provider() == "sk-openai"
    
    def test_get_api_key_for_provider_anthropic(self):
        """Test get_api_key_for_provider with Anthropic"""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-anthropic"}):
            config = RnBConfig(llm=LLMConfig(provider="anthropic"))
            
            assert config.get_api_key_for_provider() == "sk-anthropic"
    
    def test_get_api_key_for_provider_local(self):
        """Test get_api_key_for_provider with local (no key needed)"""
        config = RnBConfig(llm=LLMConfig(provider="local"))
        
        assert config.get_api_key_for_provider() is None


# =============================================================================
# RnBConfig Tests - Validation
# =============================================================================

class TestRnBConfigValidation:
    """Tests for configuration validation"""
    
    def test_validate_valid_config(self):
        """Test validation passes for valid config"""
        config = RnBConfig()  # Defaults are valid
        issues = config.validate()
        
        # Local provider doesn't need API key
        assert len(issues) == 0
    
    def test_validate_missing_openai_key(self):
        """Test validation fails when OpenAI key missing"""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("OPENAI_API_KEY", None)
            config = RnBConfig(llm=LLMConfig(provider="openai"))
            issues = config.validate()
            
            assert len(issues) == 1
            assert "OPENAI_API_KEY" in issues[0]
    
    def test_validate_missing_anthropic_key(self):
        """Test validation fails when Anthropic key missing"""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            config = RnBConfig(llm=LLMConfig(provider="anthropic"))
            issues = config.validate()
            
            assert len(issues) == 1
            assert "ANTHROPIC_API_KEY" in issues[0]
    
    def test_validate_with_api_key_set(self):
        """Test validation passes when API key is set"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            config = RnBConfig(llm=LLMConfig(provider="openai"))
            issues = config.validate()
            
            assert len(issues) == 0
    
    def test_validate_invalid_gloss_threshold(self):
        """Test validation fails for invalid gloss_threshold"""
        config = RnBConfig(operators=OperatorConfig(gloss_threshold=1.5))
        issues = config.validate()
        
        assert any("gloss_threshold" in issue for issue in issues)
    
    def test_validate_invalid_temperature(self):
        """Test validation fails for invalid temperature"""
        config = RnBConfig(llm=LLMConfig(temperature=3.0))
        issues = config.validate()
        
        assert any("temperature" in issue for issue in issues)
    
    def test_validate_invalid_max_glosses(self):
        """Test validation fails for invalid max_glosses"""
        config = RnBConfig(operators=OperatorConfig(max_glosses=0))
        issues = config.validate()
        
        assert any("max_glosses" in issue for issue in issues)
    
    def test_validate_invalid_redis_port(self):
        """Test validation fails for invalid Redis port"""
        config = RnBConfig(redis=RedisConfig(port=99999))
        issues = config.validate()
        
        assert any("port" in issue.lower() for issue in issues)


# =============================================================================
# RnBConfig Tests - Representation
# =============================================================================

class TestRnBConfigRepr:
    """Tests for string representation"""
    
    def test_repr(self):
        """Test __repr__ output"""
        config = RnBConfig(
            llm=LLMConfig(provider="openai", model="gpt-4"),
            operators=OperatorConfig(mode="hybrid")
        )
        
        repr_str = repr(config)
        
        assert "RnBConfig" in repr_str
        assert "openai" in repr_str
        assert "gpt-4" in repr_str
        assert "hybrid" in repr_str


if __name__ == "__main__":
    pytest.main([__file__, "-v"])