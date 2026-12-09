# Blood Inventory Simulation

Simulated daily inventory data and the generation script used in our graduation project
"Blood demand forecasting and inventory management".

## Source data
Original monthly data: `blood_district_hospital_bb.csv` from the Blood Bank Supply Management
dataset (CC BY 4.0): https://huggingface.co/datasets/electricsheepafrica/blood-bank-supply-management
Selected facility: BB_0075. Random seed: 42.

## How it works
Monthly collected and requested units are distributed over the days of each month
(multinomial distribution with equal daily probabilities). Expiry date = collection date + shelf life (days).
Platelet concentrate is excluded from expiry simulation in the current phase.

## Run
python data_generation_expiry_scope1.py blood_district_hospital_bb.csv --facility BB_0075 --out generated_data

## Files
- `data_generation_expiry_scope1.py`: generation script
- `blood_batches.csv`: simulated collection batches with expiry dates
- `daily_demand.csv`: simulated daily demand
- `monthly_data.csv`: original monthly records of the selected facility (not simulated)

The generated data is hypothetical and is intended to validate the methodology, not real-world accuracy.
