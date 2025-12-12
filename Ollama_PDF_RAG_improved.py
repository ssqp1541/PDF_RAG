# Ollama_PDF_RAG_improved.py
"""
개선된 PDF RAG 시스템
- 캐시 메커니즘 구현
- 검색 결과 제한
- 프롬프트 최적화
- 에러 처리 강화
- 메타데이터 포함
"""

import gradio as gr
import ollama
import os
import json
import hashlib
from pathlib import Path
from typing import Optional, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

import config

# 캐시 메타데이터 관리
def get_file_hash(file_path: str) -> str:
    """파일의 SHA256 해시를 계산"""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def load_cache_metadata() -> dict:
    """캐시 메타데이터 로드"""
    metadata_path = Path(config.VECTOR_CACHE_DIR) / config.CACHE_METADATA_FILE
    if metadata_path.exists():
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ 캐시 메타데이터 로드 실패: {e}")
            return {}
    return {}

def save_cache_metadata(metadata: dict):
    """캐시 메타데이터 저장"""
    os.makedirs(config.VECTOR_CACHE_DIR, exist_ok=True)
    metadata_path = Path(config.VECTOR_CACHE_DIR) / config.CACHE_METADATA_FILE
    try:
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"⚠️ 캐시 메타데이터 저장 실패: {e}")

def get_cache_collection_name(file_hash: str) -> str:
    """파일 해시 기반 컬렉션 이름 생성"""
    return f"pdf_cache_{file_hash[:16]}"

def is_cache_valid(file_path: str, file_hash: str) -> bool:
    """캐시가 유효한지 확인"""
    metadata = load_cache_metadata()
    
    if file_hash not in metadata:
        return False
    
    cache_info = metadata[file_hash]
    
    # 파일이 존재하고 해시가 일치하는지 확인
    if not os.path.exists(file_path):
        return False
    
    # 파일 수정 시간 확인 (선택적)
    current_mtime = os.path.getmtime(file_path)
    if cache_info.get('mtime') != current_mtime:
        return False
    
    # 벡터스토어 컬렉션 존재 확인
    collection_name = get_cache_collection_name(file_hash)
    try:
        embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
        vectorstore = Chroma(
            persist_directory=config.VECTOR_CACHE_DIR,
            embedding_function=embeddings,
            collection_name=collection_name
        )
        # 컬렉션이 존재하고 문서가 있는지 확인
        count = vectorstore._collection.count()
        return count > 0
    except Exception:
        return False

# PDF 문서 로드 및 벡터화 (단일 파일)
def load_single_pdf(file_path: str, force_reload: bool = False):
    """
    단일 PDF 문서를 로드하고 벡터화하여 검색기를 반환
    캐시가 있으면 재사용, 없으면 새로 생성
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 파일을 찾을 수 없습니다: {file_path}")
    
    # 파일 해시 계산
    file_hash = get_file_hash(file_path)
    file_mtime = os.path.getmtime(file_path)
    collection_name = get_cache_collection_name(file_hash)
    
    # 캐시 확인
    if not force_reload and is_cache_valid(file_path, file_hash):
        print(f"✅ 캐시된 벡터스토어를 재사용합니다. (파일: {os.path.basename(file_path)})")
        embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
        vectorstore = Chroma(
            persist_directory=config.VECTOR_CACHE_DIR,
            embedding_function=embeddings,
            collection_name=collection_name
        )
        return vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})
    
    # 새로 로드 및 벡터화
    file_name = os.path.basename(file_path)
    print(f"📄 PDF 문서를 로드하고 벡터화합니다... ({file_name})")
    
    try:
        loader = PyMuPDFLoader(file_path)
        docs = loader.load()
    except Exception as e:
        raise ValueError(f"❌ PDF 로드 실패 ({file_name}): {str(e)}")
    
    if not docs:
        raise ValueError(f"❗ PDF에서 텍스트를 추출할 수 없습니다. ({file_name})")
    
    print(f"✅ PDF 문서 로드 완료 ({file_name}: {len(docs)} 페이지)")
    
    # 텍스트 분할
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    splits = text_splitter.split_documents(docs)
    print(f"✅ 텍스트 분할 완료 ({file_name}: {len(splits)}개 청크)")
    
    # 임베딩 생성 및 벡터스토어 저장
    try:
        embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
        print(f"🔄 임베딩 생성 중... ({file_name})")
        
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=config.VECTOR_CACHE_DIR,
            collection_name=collection_name
        )
        vectorstore.persist()
        print(f"✅ 벡터스토어 저장 완료 ({file_name})")
        
        # 캐시 메타데이터 업데이트
        metadata = load_cache_metadata()
        metadata[file_hash] = {
            'file_path': file_path,
            'file_name': file_name,
            'mtime': file_mtime,
            'collection_name': collection_name,
            'num_chunks': len(splits),
            'num_pages': len(docs)
        }
        save_cache_metadata(metadata)
        
    except Exception as e:
        raise RuntimeError(f"❌ 벡터스토어 생성 실패 ({file_name}): {str(e)}")
    
    return vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})

# 여러 PDF 문서 로드 및 통합 검색기 생성
class MultiPDFRetriever:
    """
    여러 PDF에서 통합 검색을 수행하는 커스텀 리트리버
    각 PDF의 리트리버에서 검색하고 결과를 병합
    """
    def __init__(self, retrievers: List):
        self.retrievers = retrievers
    
    def invoke(self, query: str, k: int = None) -> List[Document]:
        """
        모든 리트리버에서 검색하고 결과를 병합
        중복 제거 및 관련성 순으로 정렬
        """
        if k is None:
            k = config.TOP_K
        
        all_docs = []
        seen_content = set()  # 중복 제거용
        
        # 각 리트리버에서 검색
        for retriever in self.retrievers:
            try:
                docs = retriever.invoke(query)
                for doc in docs:
                    # 중복 제거 (내용 기반)
                    content_hash = hash(doc.page_content[:100])  # 첫 100자로 중복 체크
                    if content_hash not in seen_content:
                        seen_content.add(content_hash)
                        all_docs.append(doc)
            except Exception as e:
                print(f"⚠️ 리트리버 검색 중 오류: {str(e)}")
                continue
        
        # 상위 k개 반환
        return all_docs[:k]

def load_multiple_pdfs(file_paths: List[str], force_reload: bool = False):
    """
    여러 PDF 문서를 로드하고 통합 검색기를 반환
    각 PDF는 독립적인 컬렉션으로 관리되며, 검색 시 모든 컬렉션에서 검색
    """
    if not file_paths:
        raise ValueError("❌ PDF 파일이 없습니다.")
    
    retrievers = []
    loaded_files = []
    
    for file_path in file_paths:
        try:
            retriever = load_single_pdf(file_path, force_reload=force_reload)
            retrievers.append(retriever)
            loaded_files.append(os.path.basename(file_path))
        except Exception as e:
            print(f"⚠️ 파일 처리 실패: {os.path.basename(file_path)} - {str(e)}")
            continue
    
    if not retrievers:
        raise RuntimeError("❌ 처리 가능한 PDF 파일이 없습니다.")
    
    print(f"✅ 총 {len(retrievers)}개의 PDF 파일이 준비되었습니다: {', '.join(loaded_files)}")
    
    # 커스텀 멀티 리트리버 생성
    return MultiPDFRetriever(retrievers)

# 문서 포맷팅 (메타데이터 포함, 여러 PDF 지원)
def format_docs(docs: List[Document]) -> str:
    """검색된 문서들을 포맷팅 (메타데이터 포함, 여러 PDF 출처 표시)"""
    formatted_parts = []
    pdf_sources = set()  # 출처 추적용
    
    for i, doc in enumerate(docs, 1):
        # 메타데이터에서 페이지 번호 추출
        page_num = doc.metadata.get('page', 'N/A')
        source = doc.metadata.get('source', 'Unknown')
        file_name = os.path.basename(source) if source != 'Unknown' else 'Unknown'
        
        # 출처 추적
        pdf_sources.add((file_name, page_num))
        
        # 문서 내용과 메타데이터 결합
        content = f"[문서 {i} - 📄 {file_name}, 페이지 {page_num}]\n{doc.page_content}"
        formatted_parts.append(content)
    
    # 여러 PDF에서 검색된 경우 명시
    unique_pdfs = set([pdf for pdf, _ in pdf_sources])
    if len(unique_pdfs) > 1:
        header = f"📚 검색된 PDF 파일: {', '.join(unique_pdfs)}\n\n"
        return header + "\n\n---\n\n".join(formatted_parts)
    
    return "\n\n---\n\n".join(formatted_parts)

# RAG 체인 동작 (여러 PDF 지원 버전)
def rag_chain(files, question: str, force_reload: bool = False) -> str:
    """
    RAG 파이프라인 실행 (여러 PDF 지원)
    files: 단일 파일 또는 파일 리스트
    """
    # 파일 처리 (Gradio의 여러 파일 업로드 지원)
    if not files:
        return "❌ PDF 파일을 업로드해주세요."
    
    # Gradio File 컴포넌트의 file_count="multiple" 사용 시 처리
    file_paths = []
    
    # 단일 파일인 경우
    if isinstance(files, str):
        file_paths = [files]
    elif hasattr(files, 'name'):  # 단일 Gradio File 객체
        file_paths = [files.name]
    elif isinstance(files, list):  # 파일 리스트
        for f in files:
            if isinstance(f, str):
                file_paths.append(f)
            elif hasattr(f, 'name'):
                file_paths.append(f.name)
            elif f:  # None이 아닌 경우
                file_paths.append(str(f))
    else:
        # 기타 경우 문자열로 변환 시도
        file_paths = [str(files)]
    
    # 유효한 파일 경로만 필터링
    file_paths = [fp for fp in file_paths if fp and os.path.exists(fp)]
    
    if not file_paths:
        return "❌ 유효한 PDF 파일이 없습니다."
    
    if not question or not question.strip():
        return "❌ 질문을 입력해주세요."
    
    try:
        # 여러 PDF 로드 및 벡터화 (캐시 활용)
        if len(file_paths) == 1:
            print(f"📚 단일 PDF 모드: {os.path.basename(file_paths[0])}")
            retriever = load_single_pdf(file_paths[0], force_reload=force_reload)
        else:
            print(f"📚 다중 PDF 모드: {len(file_paths)}개 파일")
            retriever = load_multiple_pdfs(file_paths, force_reload=force_reload)
        
        # 문서 검색
        retrieved_docs = retriever.invoke(question)
        
        if not retrieved_docs:
            return "❌ 관련 문서를 찾을 수 없습니다. 질문을 더 구체적으로 작성해 보거나 다른 PDF를 사용해 보세요."
        
        print(f"✅ {len(retrieved_docs)}개의 관련 문서 청크를 찾았습니다.")
        
        # 컨텍스트 포맷팅
        context = format_docs(retrieved_docs)
        print(f"📄 검색된 문맥 미리보기:\n{context[:500]}...\n")
        
        # 여러 PDF인 경우 프롬프트 개선
        num_pdfs = len(file_paths)
        pdf_context = f"여러 PDF 문서({num_pdfs}개)" if num_pdfs > 1 else "PDF 문서"
        
        # 프롬프트 구성 (개선된 버전)
        prompt = f"""다음은 {pdf_context}에서 검색된 관련 내용입니다:

{context}

위 내용을 바탕으로 다음 질문에 답변해주세요:

질문: {question}

답변 시 다음을 포함해주세요:
- 구체적인 답변 내용
- 여러 PDF에서 정보를 종합하여 답변 (여러 PDF인 경우)
- 참고한 PDF 파일명과 페이지 번호 (가능한 경우)
- 각 PDF 간의 정보 일치 여부나 차이점 (여러 PDF인 경우)
- 답변에 확신이 없으면 그렇게 명시해주세요"""
        
        # LLM 호출
        print(f"🤖 LLM 응답 생성 중... (모델: {config.LLM_MODEL})")
        response = ollama.chat(
            model=config.LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": config.SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        
        answer = response['message']['content']
        
        # 검색된 문서 출처 추가 (개선된 버전)
        sources_by_pdf = {}
        for doc in retrieved_docs:
            page = doc.metadata.get('page', 'N/A')
            source = os.path.basename(doc.metadata.get('source', 'Unknown'))
            if source not in sources_by_pdf:
                sources_by_pdf[source] = []
            sources_by_pdf[source].append(f"페이지 {page}")
        
        # 출처 포맷팅
        source_parts = []
        for pdf_name, pages in sources_by_pdf.items():
            unique_pages = ', '.join(set(pages))
            source_parts.append(f"{pdf_name} ({unique_pages})")
        
        sources_text = f"\n\n📚 참고 출처: {' | '.join(source_parts)}"
        return answer + sources_text
        
    except FileNotFoundError as e:
        return f"❌ 파일 오류: {str(e)}"
    except ValueError as e:
        return f"❌ 입력 오류: {str(e)}"
    except RuntimeError as e:
        return f"❌ 시스템 오류: {str(e)}"
    except Exception as e:
        return f"❌ 예상치 못한 오류 발생: {str(e)}\n\n오류 상세: {type(e).__name__}"

# Gradio 인터페이스 (여러 PDF 지원 버전)
def create_interface():
    """Gradio 인터페이스 생성 (여러 PDF 지원)"""
    
    with gr.Blocks(title=config.APP_TITLE) as iface:
        gr.Markdown(f"# {config.APP_TITLE}")
        gr.Markdown(config.APP_DESCRIPTION)
        gr.Markdown("### ✨ 새 기능: 여러 PDF 파일을 동시에 업로드하여 통합 검색 가능")
        
        with gr.Row():
            with gr.Column():
                file_input = gr.File(
                    label="📄 PDF 파일 업로드 (여러 개 선택 가능)",
                    type="filepath",
                    file_types=[".pdf"],
                    file_count="multiple"  # 여러 파일 업로드 허용
                )
                force_reload_checkbox = gr.Checkbox(
                    label="🔄 캐시 무시하고 다시 로드",
                    value=False,
                    info="체크하면 캐시를 사용하지 않고 새로 벡터화합니다"
                )
                question_input = gr.Textbox(
                    label="❓ 질문을 입력하세요",
                    placeholder="예: 여러 문서를 비교하여 주요 내용을 정리해주세요",
                    lines=3
                )
                submit_btn = gr.Button("🚀 질문하기", variant="primary")
            
            with gr.Column():
                output = gr.Textbox(
                    label="💬 답변",
                    lines=15,
                    interactive=False
                )
        
        # 예시 질문
        gr.Markdown("### 💡 예시 질문")
        examples = gr.Examples(
            examples=[
                ["이 문서의 주요 내용은 무엇인가요?"],
                ["여러 문서를 비교하여 공통점과 차이점을 정리해주세요"],
                ["모든 문서에서 언급된 주요 인물이나 조직은 누구인가요?"],
                ["핵심 요약을 3가지로 정리해주세요"],
            ],
            inputs=question_input
        )
        
        # 사용법 안내
        with gr.Accordion("📖 사용법", open=False):
            gr.Markdown("""
            ### 여러 PDF 파일 사용 방법
            
            1. **단일 PDF 사용**: 하나의 PDF 파일만 업로드하여 사용
            2. **다중 PDF 사용**: 여러 PDF 파일을 동시에 업로드하여 통합 검색
               - 여러 문서를 비교하여 답변 생성
               - 각 문서의 정보를 종합하여 더 정확한 답변 제공
               - 검색 결과에 PDF 출처가 명확히 표시됨
            
            ### RAG 정합성 향상
            
            - 여러 PDF에서 검색된 정보를 종합하여 답변
            - 각 PDF 간의 정보 일치 여부 확인
            - 출처 추적이 용이하여 신뢰성 향상
            """)
        
        # 이벤트 핸들링
        submit_btn.click(
            fn=lambda f, q, r: rag_chain(f, q, r),
            inputs=[file_input, question_input, force_reload_checkbox],
            outputs=output
        )
        
        question_input.submit(
            fn=lambda f, q, r: rag_chain(f, q, r),
            inputs=[file_input, question_input, force_reload_checkbox],
            outputs=output
        )
    
    return iface

if __name__ == "__main__":
    # 캐시 디렉토리 생성
    os.makedirs(config.VECTOR_CACHE_DIR, exist_ok=True)
    
    # 인터페이스 실행
    iface = create_interface()
    iface.launch(
        server_name="0.0.0.0",  # 모든 네트워크 인터페이스에서 접근 가능
        server_port=7860,
        share=False
    )

