from aquacrop import AquaCropModel, Crop, InitialWaterContent, Soil
from aquacrop.utils import get_filepath, prepare_weather

# Load sample weather data
weather = prepare_weather(get_filepath("tunis_climate.txt"))

# Configure the agricultural simulation
model = AquaCropModel(
    sim_start_time="1979/10/01",
    sim_end_time="1985/05/30",
    weather_df=weather,
    soil=Soil(soil_type="SandyLoam"),
    crop=Crop("Wheat", planting_date="10/01"),
    initial_water_content=InitialWaterContent(value=["FC"]),
)

# Run the simulation
model.run_model(till_termination=True)

# Display results
results = model.get_simulation_results()
print(results)
