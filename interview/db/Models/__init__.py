# db.Models package
#
# Import every model module here so SQLAlchemy registers all tables on
# Base.metadata before the lifespan calls create_all() (the engine has no
# migration framework). Importing the package is enough to load them all.
from . import HrModel, JobModels, UserModel, AnswerResultModel  # noqa: F401
