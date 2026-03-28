from dotenv import load_dotenv
load_dotenv()

from app.di import global_injector
from app.launcher import create_app
from fastapi_pagination import add_pagination
from fastapi_pagination.utils import disable_installed_extensions_check

disable_installed_extensions_check()

app = create_app(global_injector)
add_pagination(app)