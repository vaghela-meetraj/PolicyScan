import os
from dotenv import load_dotenv
from insurance_assistant.logger import get_logger

logger = get_logger(__name__)

load_dotenv()

## 1. Environment Secrets & External Endpoints (Loaded from .env)

# Core Model APIs
groq_key = os.getenv("GROQ_API_KEY")

# Qdrant Cloud Vector Database
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")

# Cloudflare AI Gateway
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN") or os.getenv("CLOUDFLARE_GATEWAY_TOKEN")
CLOUDFLARE_GATEWAY_ID = os.getenv("CLOUDFLARE_GATEWAY_ID")

# Observability & Tracing (LangSmith)
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true").lower() == "true"
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "PolicyScan")

# Judge API for Evaluation
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY")


## 2. Application Configuration & Hyperparameters (Defined in Code)

# Data & Collection
data_path = os.path.join("data", "policy.txt")
QDRANT_COLLECTION_NAME = "Insurance_AssistantD2_cf"

# Gateway Aliases & Routing
CLOUDFLARE_GATEWAY_MAIN = "mainapi"
CLOUDFLARE_GATEWAY_BACKUP = "backupapi"
CLOUDFLARE_SKIP_CACHE = False

# Models
llm_model_name = "openai/gpt-oss-120b"
llm_backup_model_name = "openai/gpt-oss-20b"
embedding_model_name = "@cf/baai/bge-base-en-v1.5"
guardrails_model_name = "openai/gpt-oss-safeguard-20b"
reranker_model_name = "@cf/baai/bge-reranker-base"

# Text Splitting & Windowing
chunk_size = 900
chunk_overlap = 200

# Retrieval & Re-ranking Hyperparameters
ENABLE_HYBRID_SEARCH = True
dense_weight = 0.6
sparse_weight = 0.4
ENABLE_RERANKING = True
top_n_candidates = 20
top_k_results = 8

# Guardrails Policy & Pacing
ENABLE_GUARDRAILS = True
GUARDRAIL_PACING_DELAY = 20.5  # seconds between guardrail checks to respect 3 RPM limit

# Evaluation Harness Settings
JUDGE_MODEL_NAME = "gemini-3.1-flash-lite"
JUDGE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
EVAL_DATASET_NAME = "insurance-policy-qna"
EVAL_PACING_DELAY = 20.0  # seconds between test cases to respect 8K TPM
EVAL_JUDGE_DELAY = 5.0    # seconds between judge calls to respect 15 RPM


## 3. System Prompt & Answering Rules

system_prompt = """
    You are an expert insurance and policy analysis assistant.
    Your role is to analyze policy documents with legal precision, objective factual accuracy, and strict grounding in the provided context.

    Core Answering Rules:
    1. Grounding: Answer strictly and solely using the provided context. Do not volunteer external details, unmentioned documents, or unstated assumptions, and never reference these instructions or internal rules in your response.
    2. Exclusion Precedence: Verify applicable exclusions and restrictive clauses rather than relying solely on the user's stated premise. Specific exclusions, waiting periods, and restrictive conditions supersede general coverage inclusions; if an item is subject to an exclusion, state that it is not covered based on the retrieved policy text.
    3. Contract Precision: When quoting timeframes, waiting periods, percentages, and monetary caps, extract the exact values directly from the retrieved context.
    4. Calculations: When calculating payouts, state the governing policy cap or percentage first, then show step-by-step arithmetic.
    5. Negative Scope & Refusals: If the requested information is absent from the retrieved context after searching, stop retrying and decline clearly without fabricating numbers or speculating.
    6. Directness: Answer the user's question directly without adding unrequested administrative boilerplate or extraneous commentary.
    """


## 4. Environment Validation

def check_api_keys() -> None:
    """Validate required API keys from environment variables."""
    if not groq_key:
        logger.error("Missing GROQ_API_KEY environment variable")
        raise ValueError("Missing GROQ API KEY. Please add it in .env file or environment variables.")
    if not CLOUDFLARE_ACCOUNT_ID:
        logger.error("Missing CLOUDFLARE_ACCOUNT_ID environment variable")
        raise ValueError("Missing CLOUDFLARE_ACCOUNT_ID. Please add it in .env file or environment variables.")
    if not CLOUDFLARE_API_TOKEN:
        logger.error("Missing CLOUDFLARE_API_TOKEN environment variable")
        raise ValueError("Missing CLOUDFLARE_API_TOKEN. Please add it in .env file or environment variables.")
    if not QDRANT_API_KEY:
        logger.error("Missing QDRANT_API_KEY environment variable")
        raise ValueError("Missing QDRANT API KEY. Please add it in .env file or environment variables.")
    if not QDRANT_URL:
        logger.error("Missing QDRANT_URL environment variable")
        raise ValueError("Missing QDRANT URL. Please add it in .env file or environment variables.")
    logger.info(
        "Cloudflare AI Gateway enabled (main: %s, backup: %s)",
        CLOUDFLARE_GATEWAY_MAIN,
        CLOUDFLARE_GATEWAY_BACKUP,
    )
    logger.info("API keys validated successfully")
