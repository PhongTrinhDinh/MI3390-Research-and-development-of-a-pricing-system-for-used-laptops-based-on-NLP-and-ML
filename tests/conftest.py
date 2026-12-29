from pyspark.ml.param import Params

# shortcut: shield PySpark ABC subclasses from zope.interface ClassProvides descriptor injected by scrapy during full-suite pytest runs
Params.__provides__ = None
