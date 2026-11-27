import re
from pathlib import Path

source = Path("expand_development.py").read_text()

source = source.replace(
    "from seasonal_features import extract_weather_features",
    """from seasonal_features import extract_weather_features
from climate_shift import generate_shifted_weather""",
)

start = source.index("def apply_shift(")
end = source.index("records = []", start)

source = source[:start] + source[end:]

source, replacements = re.subn(
    r"apply_shift\s*\(\s*weather\s*,\s*region\s*,"
    r"\s*year\s*,\s*scenario\s*,?\s*\)",
    "generate_shifted_weather(region, scenario)",
    source,
)

assert replacements == 1, f"Expected one replacement, found {replacements}"

source = source.replace(
    "new_data.to_csv(",
    'new_data["Split"] = "development"\n'
    'expanded["Split"] = "development"\n\n'
    "new_data.to_csv(",
)

source = source.replace(
    "additional_development.csv", "additional_development_standardized.csv"
)

source = source.replace(
    "expanded_development.csv", "expanded_development_standardized.csv"
)

compile(source, "expand_development_standardized.py", "exec")

output = Path("expand_development_standardized.py")
output.write_text(source)

print("Function replacement successful")
print("Syntax verification passed")
print("Standardized generator created:", output)
