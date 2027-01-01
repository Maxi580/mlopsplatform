from sqlalchemy import MetaData

# Every domain module adds its tables here; a schema change means recreating the database.
metadata = MetaData()
