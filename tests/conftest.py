from gradio.components.base import Component
from pyspark.ml.param import Params

# shortcut: shield ABC subclasses from zope.interface ClassProvides descriptor injected by scrapy during full-suite pytest runs
Component.__provides__ = None
Params.__provides__ = None
