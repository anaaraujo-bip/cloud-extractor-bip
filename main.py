"""
ESG Document Extractor - Private Local GPU Processing
Deploy no Google Cloud Run com GPU NVIDIA
100% LOCAL - Sem chamadas externas de API

Suporta: PDF, DOCX, PPTX, XLSX, Imagens (JPG, PNG), URLs
OCR Avançado - Processamento Totalmente Privado
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from docstrange import DocumentExtractor
import os
import logging
from typing import Dict, List, Optional
from datetime import datetime
import tempfile

# Configuração de logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="ESG Document Extractor - Private Local GPU",
    description="API privada 100% local com DocStrange + GPU no GCP",
    version="3.4.2"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configurações
USE_GPU = os.getenv("USE_GPU", "true").lower() == "true"
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 50 * 1024 * 1024))  # 50MB

# 🔒 FORÇAR MODO OFFLINE - Bloqueia qualquer tentativa de chamada externa
os.environ["DOCLING_OFFLINE_MODE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["FORCE_OFFLINE_MODE"] = "1"
logger.info("🔒 Modo OFFLINE forçado - 100% privado")

# Inicializar DocStrange em modo LOCAL
extractor = None

def get_extractor():
    """
    Lazy loading do DocumentExtractor em MODO LOCAL
    - GPU Mode: Processamento totalmente local com CUDA
    - Sem chamadas externas de API
    - 100% Privado e seguro
    """
    global extractor
    if extractor is None:
        try:
            if USE_GPU:
                logger.info("🚀 Inicializando DocStrange em MODO GPU LOCAL...")
                # Modo GPU local - processamento totalmente privado
                # ENV vars forçam modo offline (definidas acima e no Dockerfile)
                # DocStrange respeita as ENVs: DOCLING_OFFLINE_MODE, TRANSFORMERS_OFFLINE, etc
                extractor = DocumentExtractor(cpu=False)
                logger.info("✅ DocStrange inicializado com GPU LOCAL!")
                logger.info("🔒 Modo privado: ENV vars forçam modo offline")
            else:
                logger.info("🚀 Inicializando DocStrange em MODO CPU LOCAL...")
                # Modo CPU local - processamento totalmente privado
                extractor = DocumentExtractor(cpu=True)
                logger.info("✅ DocStrange inicializado com CPU LOCAL!")
                logger.info("🔒 Modo privado: ENV vars forçam modo offline")
        except Exception as e:
            logger.error(f"❌ Erro ao inicializar DocStrange: {e}", exc_info=True)
            # Fallback: usar modo básico sem neural processing
            logger.warning("⚠️ Tentando fallback para modo básico (sem GPU)...")
            try:
                extractor = DocumentExtractor(cpu=True, ocr_enabled=False)
                logger.info("✅ DocStrange inicializado em modo básico (sem OCR)!")
                logger.info("🔒 Modo privado: ENV vars forçam modo offline")
            except Exception as e2:
                logger.error(f"❌ Fallback também falhou: {e2}", exc_info=True)
                raise Exception(f"Não foi possível inicializar DocStrange: {e}")
    return extractor

# Models
class ExtractionResult(BaseModel):
    text: str
    markdown: str
    html: Optional[str] = None
    tables: Optional[str] = None
    structured_data: Optional[Dict] = None
    pages: Optional[int] = None
    format: str
    chars_count: int
    processing_time_ms: int
    processed_by: str = "private_local_gpu"
    method: str = "local_gpu"  # Campo para compatibilidade com backend
    timestamp: str

# Formatos suportados (DocStrange)
SUPPORTED_FORMATS = {
    'pdf': ['.pdf'],
    'image': ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'],
    'document': ['.docx', '.doc'],
    'presentation': ['.pptx', '.ppt'],
    'spreadsheet': ['.xlsx', '.xls', '.csv']
}

def get_file_type(filename: str) -> str:
    """Detecta o tipo de arquivo"""
    ext = os.path.splitext(filename.lower())[1]
    for file_type, extensions in SUPPORTED_FORMATS.items():
        if ext in extensions:
            return file_type
    return 'unknown'

def add_page_markers_to_text(text: str, pdf_path: str) -> str:
    """
    Adiciona marcadores de página no texto extraído baseado nas páginas reais do PDF.
    Usa PyMuPDF para obter o texto de cada página separadamente.
    """
    try:
        import fitz  # PyMuPDF
        
        doc = fitz.open(pdf_path)
        marked_text = ""
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text()
            
            # Adicionar marcador de página
            marked_text += f"\n\n[PÁGINA {page_num + 1}]\n\n{page_text}"
        
        doc.close()
        return marked_text if marked_text else text
    except Exception as e:
        logger.error(f"Erro ao adicionar marcadores de página: {e}")
        return text

# Startup event para pre-warm do extractor
@app.on_event("startup")
def startup_event():
    """
    Pre-warm do DocStrange no startup para evitar cold start
    Não async porque get_extractor() é síncrono
    """
    try:
        logger.info("🔥 Pre-warming DocStrange...")
        get_extractor()
        logger.info("✅ DocStrange pre-warmed e pronto!")
    except Exception as e:
        logger.error(f"⚠️ Erro no pre-warm (serviço continuará): {e}", exc_info=True)

# Health check
@app.get("/")
async def root():
    """Status e informações do serviço"""
    return {
        "service": "ESG Document Extractor - Private Local GPU",
        "status": "healthy",
        "mode": "local_gpu" if USE_GPU else "local_cpu",
        "privacy": "100% local processing - no external API calls",
        "supported_formats": SUPPORTED_FORMATS,
        "version": "3.0.0"
    }

@app.get("/health")
async def health():
    """Health check detalhado com status GPU"""
    gpu_status = "unknown"
    gpu_name = "N/A"
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_status = "available"
            gpu_name = torch.cuda.get_device_name(0)
        else:
            gpu_status = "not_available"
    except:
        gpu_status = "torch_not_loaded"
    
    return {
        "status": "healthy",
        "docstrange_mode": "local_gpu" if USE_GPU else "local_cpu",
        "gpu_status": gpu_status,
        "gpu_name": gpu_name,
        "docstrange_ready": extractor is not None,
        "privacy_mode": "100% local - no external calls",
        "supported_formats": list(SUPPORTED_FORMATS.keys()),
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/extract/document", response_model=ExtractionResult)
async def extract_document(
    file: UploadFile = File(...),
    output_format: str = Form("markdown"),
    extract_fields: Optional[str] = Form(None)
):
    """
    Extrai conteúdo de múltiplos formatos - PROCESSAMENTO 100% LOCAL
    
    Formatos suportados:
    - PDF (.pdf) - com OCR se necessário
    - Imagens (.jpg, .jpeg, .png, .bmp, .tiff, .webp) - OCR avançado
    - Word (.docx, .doc)
    - PowerPoint (.pptx, .ppt)
    - Excel (.xlsx, .xls)
    - CSV (.csv)
    
    Output formats: markdown, json, html, csv
    
    🔒 Privacidade: Todo processamento ocorre localmente na GPU, sem envio de dados externos
    """
    start_time = datetime.now()
    
    try:
        # Detectar tipo de arquivo
        file_type = get_file_type(file.filename)
        
        if file_type == 'unknown':
            raise HTTPException(
                status_code=400,
                detail=f"Formato não suportado. Formatos aceitos: {SUPPORTED_FORMATS}"
            )
        
        # Ler conteúdo
        content = await file.read()
        
        # Validar tamanho
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"Arquivo muito grande. Máximo: {MAX_FILE_SIZE / 1024 / 1024}MB"
            )
        
        logger.info(f"📄 Processando {file_type}: {file.filename} ({len(content) / 1024:.2f}KB) - LOCAL GPU")
        
        # Salvar temporariamente
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name
        
        try:
            # Processar com DocStrange LOCAL
            doc_extractor = get_extractor()
            
            logger.info("🔧 Executando extração LOCAL (GPU)...")
            result = doc_extractor.extract(temp_path)
            logger.info("✅ Extração LOCAL concluída!")
            
            # Extrair conteúdo baseado no formato solicitado
            text = result.extract_text()
            markdown = result.extract_markdown()
            
            # Se for PDF, adicionar marcadores de página no texto
            if file_type == 'pdf':
                text = add_page_markers_to_text(text, temp_path)
                markdown = add_page_markers_to_text(markdown, temp_path)
            
            html = None
            csv_data = None
            structured_data = None
            
            if output_format == "html":
                html = result.extract_html()
            elif output_format == "csv":
                csv_data = result.extract_csv()
            elif output_format == "json" and extract_fields:
                # Extração estruturada de campos específicos
                fields_list = [f.strip() for f in extract_fields.split(',')]
                structured_data = result.extract_data(specified_fields=fields_list)
            
            # Limpar arquivo temporário
            os.unlink(temp_path)
            
            # Calcular tempo de processamento
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            
            extraction_result = ExtractionResult(
                text=text,
                markdown=markdown,
                html=html,
                tables=csv_data,
                structured_data=structured_data,
                format=file_type,
                chars_count=len(text),
                processing_time_ms=int(processing_time),
                processed_by="private_local_gpu" if USE_GPU else "private_local_cpu",
                method="local_gpu" if USE_GPU else "local_cpu",  # Campo para backend
                timestamp=datetime.utcnow().isoformat()
            )
            
            logger.info(f"✅ Processado LOCALMENTE: {len(text)} chars em {processing_time:.0f}ms")
            
            return extraction_result
            
        finally:
            # Garantir limpeza do arquivo temporário
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Erro na extração LOCAL: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Erro ao processar documento: {str(e)}")

@app.post("/extract/url")
async def extract_from_url(url: str = Form(...), output_format: str = Form("markdown")):
    """
    Extrai conteúdo de uma URL - PROCESSAMENTO LOCAL
    
    - Baixa conteúdo da URL
    - Processa LOCALMENTE com GPU
    - Extrai texto estruturado
    - Converte para Markdown
    
    🔒 Privacidade: Processamento local após download
    """
    start_time = datetime.now()
    
    try:
        logger.info(f"🌐 Processando URL LOCALMENTE: {url}")
        
        # Processar com DocStrange LOCAL
        doc_extractor = get_extractor()
        result = doc_extractor.extract(url)
        
        text = result.extract_text()
        markdown = result.extract_markdown()
        html = None
        
        if output_format == "html":
            html = result.extract_html()
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return ExtractionResult(
            text=text,
            markdown=markdown,
            html=html,
            format="url",
            chars_count=len(text),
            processing_time_ms=int(processing_time),
            processed_by="private_local_gpu" if USE_GPU else "private_local_cpu",
            method="local_gpu" if USE_GPU else "local_cpu",  # Campo para backend
            timestamp=datetime.utcnow().isoformat()
        )
        
    except Exception as e:
        logger.error(f"❌ Erro ao processar URL: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Erro ao processar URL: {str(e)}")

# Manter compatibilidade com endpoint antigo
@app.post("/extract/pdf", response_model=ExtractionResult)
async def extract_pdf_legacy(file: UploadFile = File(...)):
    """Endpoint legado para extração de PDF (mantido para compatibilidade)"""
    return await extract_document(file=file, output_format="markdown", extract_fields=None)

@app.get("/metrics")
async def metrics():
    """Métricas e status do sistema"""
    gpu_memory = 0
    try:
        import torch
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated(0) / 1024**2  # MB
    except:
        pass
    
    return {
        "docstrange_mode": "local_gpu" if USE_GPU else "local_cpu",
        "extractor_initialized": extractor is not None,
        "supported_formats": len(SUPPORTED_FORMATS),
        "gpu_memory_mb": round(gpu_memory, 2),
        "privacy": "100% local processing"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
