"""Falcon application for PhiloLogic5.

Replaces dispatcher.py as the Gunicorn WSGI entry point.

Usage:
    gunicorn --config gunicorn.conf.py app:application
"""

import traceback

import falcon

from middleware import (
    CORSMiddleware,
    CleanupMiddleware,
    PhiloDBMiddleware,
    is_database_name,
)
from philologic.runtime.exceptions import BadRequest, NotFound
from philologic.runtime.multi_word_search import warm_up
from resources.reports import ReportResource
from resources.scripts import ScriptResource
from resources.spa import spa_handler
from resources.static import StaticResource
from resources.streaming import (
    AccessRequestResource,
    ExportResultsResource,
    ResolveCiteResource,
)


class StripURLPrefix:
    """WSGI middleware that strips the deployment URL prefix from PATH_INFO.

    PhiloLogic5 databases live at URLs like /philologic5/mydb/scripts/...
    where /philologic5 is a deployment prefix (determined by the web server).
    Falcon routes expect /{db_name}/scripts/... so we need to strip the prefix.

    This middleware finds the database name in the URL path (by checking each
    component against PHILOLOGIC_DB_ROOT) and strips everything before it,
    adjusting SCRIPT_NAME and PATH_INFO per the WSGI spec.
    """

    def __init__(self, app):
        self.app = app

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "")
        # Collapse consecutive slashes (e.g. /philologic/dbname//scripts/ => /philologic/dbname/scripts/)
        while "//" in path:
            path = path.replace("//", "/")
        environ["PATH_INFO"] = path
        parts = path.split("/")
        for i, part in enumerate(parts):
            if is_database_name(part):
                prefix = "/".join(parts[:i])
                environ["SCRIPT_NAME"] = environ.get("SCRIPT_NAME", "") + prefix
                environ["PATH_INFO"] = "/" + "/".join(parts[i:])
                break
        return self.app(environ, start_response)


def create_app():
    falcon_app = falcon.App(
        middleware=[
            CORSMiddleware(),
            PhiloDBMiddleware(),
            CleanupMiddleware(),
        ]
    )

    # What the runtime refuses, wherever it is raised (the streaming resources don't catch it)
    def bad_request(req, resp, ex, params):
        raise falcon.HTTPBadRequest(description=str(ex))

    def not_found(req, resp, ex, params):
        raise falcon.HTTPNotFound(description=str(ex))

    falcon_app.add_error_handler(BadRequest, bad_request)
    falcon_app.add_error_handler(NotFound, not_found)

    # Reports: /{db_name}/reports/{report_name}.py
    falcon_app.add_route("/{db_name}/reports/{report_name}.py", ReportResource())

    # Special scripts (export, auth, redirect)
    falcon_app.add_route("/{db_name}/scripts/export_results.py", ExportResultsResource())
    falcon_app.add_route("/{db_name}/scripts/access_request.py", AccessRequestResource())
    falcon_app.add_route("/{db_name}/scripts/resolve_cite.py", ResolveCiteResource())

    # Standard JSON/HTML scripts: /{db_name}/scripts/{script_name}.py
    falcon_app.add_route("/{db_name}/scripts/{script_name}.py", ScriptResource())

    # Static files
    falcon_app.add_route("/{db_name}/assets/{filepath:path}", StaticResource("assets"))
    falcon_app.add_route("/{db_name}/img/{filepath:path}", StaticResource("img"))
    falcon_app.add_route("/{db_name}/favicon.ico", StaticResource("favicon"))

    # SPA fallback — catches all unmatched routes
    falcon_app.add_sink(spa_handler, prefix="/")

    return StripURLPrefix(falcon_app)


application = create_app()

# Ready the search kernels here, before gunicorn forks the workers (preload_app): else each worker's first searches
# wait for them. A failure leaves them to be readied by the searches, as they were.
try:
    warm_up()
except Exception:  # noqa: BLE001
    traceback.print_exc()
