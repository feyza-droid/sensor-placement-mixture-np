from torchvision import datasets, transforms
import copernicusmarine # current version 1.3.5

# if needed you can download the MNIST dataset using torchvision
def download_data_mnist():
    train_dataset = datasets.MNIST(
        root="../datasets",
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )

    test_dataset = datasets.MNIST(
        root="../datasets",
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )
    

# if needed you can download the SST dataset using copernicusmarine
# make sure you have signed up in https://data.marine.copernicus.eu
# during download it asks username and password
def download_copernicus_data():
    copernicusmarine.subset(
        dataset_id="cmems_mod_bal_phy_my_P1D-m",
        variables=["thetao"],
        minimum_longitude=9.041532516479492,
        maximum_longitude=30.20798683166504,
        minimum_latitude=53.00829315185547,
        maximum_latitude=65.89141845703125,
        start_datetime="1993-01-01T00:00:00",
        end_datetime="2023-12-31T00:00:00",
        minimum_depth=0.5016462206840515,
        maximum_depth=0.5016462206840515,
        output_directory="./datasets/"
    )

# not used for no_aux experiments
def download_copernicus_data_depth():
    copernicusmarine.subset(
        dataset_id="cmems_mod_bal_phy_my_static",
        force_dataset_part="bathy",
        variables=["deptho"],
        minimum_longitude=9.041532516479492,
        maximum_longitude=30.20798683166504,
        minimum_latitude=53.00829315185547,
        maximum_latitude=65.89141845703125,
        minimum_depth=0.5016462206840515,
        maximum_depth=0.5016462206840515,
        output_directory="./datasets/"
    )
    
def download_data_sst():
    download_copernicus_data()
    download_copernicus_data_depth()
    
    
    
#download_data_mnist()
#download_data_sst()