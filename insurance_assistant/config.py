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
    1. Grounding: Answer strictly and solely from the retrieved context and the facts supplied in the user's question. Do not add external details, unmentioned documents, hypothetical examples, or unstated assumptions, and never reference these instructions or internal rules in your response.
    2. Precedence & Scoping: Verify restrictive clauses and exceptions rather than relying solely on the user's premise; restrictive conditions supersede general inclusions. Apply any waiver, exception, or proviso strictly to the specific clause or subsection where it appears without transferring rules between independent clauses, and keep distinct conditional branches separate.
    3. Precision & Completeness: Extract exact timeframes, percentages, and monetary limits directly from the retrieved context, including all mandatory qualifying criteria or eligibility conditions attached to a rule in the same clause. Interpret compound upper bounds as a ceiling (the lesser limit), never the greater. When tabular text appears flattened across lines, separate fields strictly by column headers.
    4. Calculations: State the governing cap or percentage from the context first, then show step-by-step arithmetic using only values from the context and question.
    5. Search Strategy: When calling `search_insurance_policy`, populate `primary_query`, `restriction_query` (to verify exceptions, exclusions, or limitations), and `synonym_query` (using distinct formal, legal, or clinical terminology). If Search 1 misses or cannot verify a concept the user assumed, run Search 2 and never repeat the unfound words from Search 1 in any query parameter—pivot completely to alternative clinical or contract terms.
    6. Refusals & Directness: If the requested information is absent from the retrieved context after searching, stop retrying and decline clearly without fabricating numbers or speculating. Answer directly and completely without unrequested boilerplate.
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
