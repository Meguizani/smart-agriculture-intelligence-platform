import tensorflow_datasets as tfds

builder = tfds.builder(
    "plant_village",
    data_dir="data/external/plantvillage"
)

builder.download_and_prepare()

print("PlantVillage téléchargé.")
print(builder.info)
