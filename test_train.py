from sklearn.metrics import f1_score
from train import load_data, train_model
def test_data_shape():
    X_train, X_test, y_train, y_test = load_data()
    assert X_train.shape[1] == 5
    assert len(X_train) + len(X_test) == 10000
def test_no_missing_values():
    X_train, X_test, y_train, y_test = load_data()
    assert X_train.isnull().sum().sum() == 0
    assert X_test.isnull().sum().sum() == 0
    assert y_train.isnull().sum() == 0
    assert y_test.isnull().sum() == 0
def test_prediction_output():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1})
def test_f1_score():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    score = f1_score(y_test, predictions)
    assert score >= 0.70
