import mlflow
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from config import config
from processing import data_handling
from trained_model import evaluation


def train_model():
    csv_file = (config.DATASET_URL)
    df = data_handling.load_dataset(csv_file,config.SEPERATOR)

    X = df.drop([config.TARGET], axis=1)
    y = df[config.TARGET]

    x_train,x_test,y_train,y_test = train_test_split(X, y, test_size=config.TEST_SIZE, random_state=42)
   
    mlflow.set_experiment("ElasticNet_wine_quality")
    with mlflow.start_run(run_name="ElasticNet"):
        alpha = config.ALPHA
        l1_ratio = config.L1_RATIO 

        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)

        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(x_train, y_train)

        # save serialize model
        data_handling.save_model(lr)

        # load model, deserialize model
        final_model = data_handling.load_model(config.MODEL_NAME)

        predictions = final_model.predict(x_test)

        rmse, mae, r2 = evaluation.evaluation_metrics(y_test, predictions)

        print("rmse: %s" % rmse)
        print("mae: %s" % mae)
        print("r2: %s" % r2)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(lr, "ElasticNet", serialization_format="cloudpickle")


if __name__ == "__main__":
    train_model()

