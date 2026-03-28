from injector import Injector, singleton
from app.settings.settings import Settings, unsafe_typed_settings
from app.components.llm.llm_component import LLMComponent
from app.components.embedding.embedding_component import EmbeddingComponent
from app.components.vector_store.vector_store_component import VectorStoreComponent
from app.components.node_store.node_store_component import NodeStoreComponent
from app.components.ingest.ingest_component import IngestComponent
from app.server.ingest.ingest_service import IngestService
from app.server.chat.chat_service import ChatService
from app.server.cache.cache_service import CacheService
from app.components.entity.entity_component import EntityComponent

def create_application_injector(settings: Settings) -> Injector:
    _injector = Injector(auto_bind=True)
    _injector.binder.bind(Settings, to=settings, scope=singleton)
    
    # Core Components
    _injector.binder.bind(LLMComponent, scope=singleton)
    _injector.binder.bind(EmbeddingComponent, scope=singleton)
    _injector.binder.bind(VectorStoreComponent, scope=singleton)
    _injector.binder.bind(NodeStoreComponent, scope=singleton)
    _injector.binder.bind(IngestComponent, scope=singleton)
    _injector.binder.bind(EntityComponent, scope=singleton)
    
    # Services
    _injector.binder.bind(IngestService, scope=singleton)
    _injector.binder.bind(ChatService, scope=singleton)
    _injector.binder.bind(CacheService, scope=singleton)
    
    return _injector

global_injector: Injector = create_application_injector(unsafe_typed_settings)
