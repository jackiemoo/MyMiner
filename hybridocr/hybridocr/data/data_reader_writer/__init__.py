from .base import DataReader, DataWriter
from .dummy import DummyDataWriter
from .filebase import FileBasedDataReader, FileBasedDataWriter

try:
    from .multi_bucket_s3 import MultiBucketS3DataReader, MultiBucketS3DataWriter
    from .s3 import S3DataReader, S3DataWriter
except ImportError:  # 本地文件链路不依赖 S3 相关实现
    MultiBucketS3DataReader = None
    MultiBucketS3DataWriter = None
    S3DataReader = None
    S3DataWriter = None

__all__ = [
    "DataReader",
    "DataWriter",
    "FileBasedDataReader",
    "FileBasedDataWriter",
    "S3DataReader",
    "S3DataWriter",
    "MultiBucketS3DataReader",
    "MultiBucketS3DataWriter",
    "DummyDataWriter",
]





