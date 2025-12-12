# config.py - 설정 파일
"""
PDF RAG 시스템 설정
"""

# 모델 설정
LLM_MODEL = "llama3"  # Ollama LLM 모델명
EMBEDDING_MODEL = "mxbai-embed-large"  # 임베딩 모델명

# 텍스트 분할 설정
CHUNK_SIZE = 1000  # 청크 크기
CHUNK_OVERLAP = 200  # 청크 오버랩

# 검색 설정
TOP_K = 5  # 검색할 문서 청크 개수 (상위 K개)

# 벡터스토어 설정
VECTOR_CACHE_DIR = "chroma_pdf_cache"  # 벡터 캐시 디렉토리
CACHE_METADATA_FILE = "cache_metadata.json"  # 캐시 메타데이터 파일

# 프롬프트 설정
SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on PDF documents.

Instructions:
1. Read the provided context carefully
2. Answer the question using only information from the context
3. If the context doesn't contain enough information, say so clearly
4. Include page numbers when referencing specific information
5. Answer in Korean with appropriate emojis
6. Be concise but complete in your answers"""

# UI 설정
APP_TITLE = "LLaMA 3 - PDF 기반 질문 응답 (다중 PDF 지원)"
APP_DESCRIPTION = "PDF 파일(여러 개 가능)을 올리고 질문을 입력하면, 해당 내용을 기반으로 LLaMA 3가 한국어로 답변해 줍니다. 여러 PDF를 동시에 업로드하여 통합 검색 및 비교 분석이 가능합니다."

