from core.dataset import ExcelDatasetLoader


loader = ExcelDatasetLoader()

dataset = loader.load(
    excel_path="data/Dataset_nacre_test.xlsx",
    images_root="data/raw",
)

print("\nDATASET SUMMARY")
print(dataset.summary())

print("\nVALIDATION")
print(dataset.validation_report.summary())

print("\nLOADER ERRORS")
for error in loader.errors:
    print(error)

print("\nINDIVIDUALS")
for individual in dataset.get_individuals():
    print(individual)

print("\nMICRO IMAGES")
for image in dataset.micro_images[:5]:
    print(
        image.filename,
        image.magnification,
        image.individual_id,
    )

print("\nMACRO REFLECTANCE SERIES")

series = dataset.get_reflectance_series(
    lot=20,
    individual=1,
)

for image in series:
    print(
        image.filename,
        image.illumination_angle,
        image.exposure_time,
    )