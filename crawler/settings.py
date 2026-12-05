import os

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DATABASE = os.getenv("MONGO_DATABASE") or os.getenv("MONGO_DB") or "scrapy_db"
MONGO_COLL_RAW = os.getenv("MONGO_COLL_RAW") or "Laptop_Crawler"

BOT_NAME = "Crawler"

SPIDER_MODULES = ["spiders"]
NEWSPIDER_MODULE = "spiders"

ROBOTSTXT_OBEY = False

COOKIES_ENABLED = False

CONCURRENT_REQUESTS = 8
CONCURRENT_REQUESTS_PER_DOMAIN = 4

DOWNLOAD_DELAY = 2.0
DOWNLOAD_DELAY_JITTER = 0.5

AUTOTHROTTLE_ENABLE = True
AUTOTHROTTLE_START_DELAY = 2.0
AUTOTHROTTLE_MAX_DELAY = 10.0
AUTOTHROTTLE_TARGET_CONCURRENCY = 1.0
AUTOTHROTTLE_DEBUG = False

DOWNLOADER_MIDDLEWARES = {
    "scrapy.downloadermiddlewares.useragent.UserAgentMiddleware": None,
    "middlewares.RotateIdentityMiddleware": 400,
    #"middlewares.RotateProxyMiddleware": 410,
}

ITEM_PIPELINES = {
    "pipeline.MongoPipeline": 300,
}

RETRY_ENABLED = True
RETRY_TIMES = 3
RETRY_HTTP_CODES = [429, 500, 502, 503, 504]