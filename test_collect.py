"""Example of DataFrame.collect(): builds a small in-memory Spark DataFrame
and iterates over the returned Row objects."""

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("CollectExample").getOrCreate()

# In-memory data; no external table required
data = [
    ("John", 28, "Engineering"),
    ("Jane", 34, "Marketing"),
    ("Sam", 41, "Sales"),
]
columns = ["name", "age", "department"]

df = spark.createDataFrame(data, columns)

# collect() returns a list of Row objects to the driver
rows = df.collect()

for i in rows:
    print(f"{i['name']}: {i['age']}: {i['department']}")

