"""Input contract for 饮料灌装头工况密度."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-bottle-fill-density'
TITLE = '饮料灌装头工况密度'
METHOD = '二维平滑直方图密度'
TEAM = '原町商超配饮试生产线'
WORKFLOW = '用称重采样记录不同灌装头的液量偏差和泡沫清退时间，按单一均匀公差会漏掉少见组合。'
DOWNSTREAM = '向换班取样员交接占用分箱、稀有灌装记录及适用的参考范围。'
RESOURCE = 'fill-cycles'
SAMPLE_FILE = 'filler-head-C6.csv'
MIN_ROWS = 35


PRIMARY_OUTPUT = 'filling_log_density'


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    volume_delta_ml: float = Field(ge=-60, le=60)
    foam_clearance_s: float = Field(ge=0, le=84)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    bins: int = Field(8, ge=4, le=14)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
