from pathlib import Path

import numpy as np
import pandas as pd


def time_of_the_day(data: pd.Series):
    time_col = pd.to_datetime(data, format="mixed").dt.hour
    return np.select(
        condlist=[
            time_col.between(6, 12, inclusive="left"),
            time_col.between(12, 17, inclusive="left"),
            time_col.between(17, 20, inclusive="left"),
            time_col.between(20, 24, inclusive="left"),
        ],
        choicelist=["morning", "afternoon", "evening", "night"],
        default="mid_night",
    )


def data_cleaning(data: pd.DataFrame):
    data = data.rename(
        {
            "Delivery_person_ID": "Rider_ID",
            "Delivery_person_Age": "Age",
            "Delivery_person_Ratings": "Ratings",
            "Delivery_location_latitude": "Delivery_latitude",
            "Delivery_location_longitude": "Delivery_longitude",
            "Time_Orderd": "Order_time",
            "Time_Order_picked": "Order_picked_Time",
            "Weatherconditions": "Weather",
            "Road_traffic_density": "traffic",
            "City": "city_type",
            "Time_taken(min)": "time_taken",
        },
        axis=1,
    ).rename(str.lower, axis=1)
    minor_df_index = data[data["age"].astype("float") < 18].index.tolist()
    six_rating_index = data[data["ratings"].astype("float") > 5].index.tolist()
    return (
        data
        .drop(columns='id')
        .drop(index=minor_df_index)
        .drop(index=six_rating_index)
        .replace("NaN ",np.nan)
        .assign(
            # assign city_name from Rider_id
            city_name = lambda x : x['rider_id'].str.split("RES").str.get(0),
            # conver age and rating to float
            age = lambda x : x['age'].astype(float),
            ratings = lambda x : x['ratings'].astype(float),
            # reasturent and delivery lat and long
            restaurant_latitude = lambda x : np.where(x['restaurant_latitude'].abs()<1,np.nan,x['restaurant_latitude'].abs()),
            restaurant_longitude = lambda x : np.where(x['restaurant_longitude'].abs()<1,np.nan,x['restaurant_longitude'].abs()),
            delivery_latitude =	lambda x : np.where(x['delivery_latitude'].abs()<1,np.nan,x['delivery_latitude'].abs()),
            delivery_longitude = lambda x : np.where(x['delivery_longitude'].abs()<1,np.nan,x['delivery_longitude'].abs()),
            #correct order date format
            order_date= lambda x : pd.to_datetime(x['order_date'],dayfirst=True),
            day = lambda x : x['order_date'].dt.day,
            month = lambda x : x['order_date'].dt.month,
            day_of_week = lambda x : x['order_date'].dt.day_name(),
            is_weakend = lambda x : x['order_date'].dt.day_name().isin(["Sunday","Saterday"]).astype(int),
            # Time based Data
            order_time = lambda x : pd.to_datetime(x['order_time'],format="mixed"),
            order_picked_time = lambda x : pd.to_datetime(x['order_picked_time'],format="mixed"),
            order_time_minits = lambda x : (x['order_picked_time']-x['order_time']).dt.seconds/60,
            order_time_of_day = lambda x : x['order_time'].pipe(time_of_the_day),
            # categorical column
            weather = lambda x : x['weather'].str.replace("conditions ","").str.lower().replace("NaN",np.nan),
            traffic = lambda x : x['traffic'].str.strip().str.lower(),
            type_of_order = lambda x : x['type_of_order'].str.strip().str.lower(),
            type_of_vehicle = lambda x : x['type_of_vehicle'].str.strip().str.lower(),
            festival = lambda x : x['festival'].str.strip().str.lower(),
            city_type = lambda x : x['city_type'].str.strip().str.lower(),
            multiple_deliveries = lambda x : x['multiple_deliveries'].astype('float'),
            #target modification
            time_taken_in_mimints = lambda x : x['time_taken'].str.replace("(min) ","").astype('int')
        ).drop(columns=["order_time","order_picked_time"])
    )



def calculate_haversine_distance(data: pd.DataFrame):
    lat1 = data["restaurant_latitude"]
    lon1 = data["restaurant_longitude"]
    lat2 = data["delivery_latitude"]
    lon2 = data["delivery_longitude"]

    lat1, lon1, lat2, lon2 = map(np.radians,[lat1, lon1, lat2, lon2])

    dlon = lon2-lon1
    dlat = lat2-lat1

    a = np.sin(dlat/2.0)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2

    c= 2* np.arcsin(np.sqrt(a))
    distance= 6371 * c
    return(
        data.assign(
            distance = distance
        )
    )


def perform_data_clean(data: pd.DataFrame, location_to_save: Path):
    cleaned_data = data.pipe(data_cleaning).pipe(calculate_haversine_distance)

    cleaned_data.to_csv(location_to_save)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parents[2]
    data_path = project_dir / "data" / "raw" / "swiggy.csv"
    df = pd.read_csv(data_path)

    cleaned_data_path = project_dir / "data" / "processed" / "cleaned_swiggy.csv"
    perform_data_clean(df, cleaned_data_path)