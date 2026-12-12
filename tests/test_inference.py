from churn_prediction.inference import predict_churn
from churn_prediction.model import train_and_evaluate
from test_model import make_telco_frame


def _fitted_model_and_customer():
    frame = make_telco_frame()
    model, _ = train_and_evaluate(frame, random_state=7)
    customer = frame.drop(columns="Churn").iloc[0].to_dict()
    return model, customer


def test_predict_churn_accepts_unknown_category():
    model, customer = _fitted_model_and_customer()
    customer["InternetService"] = "Satellite"

    result = predict_churn(model, customer)

    assert isinstance(result["will_churn"], bool)


def test_predict_churn_returns_bounded_probability():
    model, customer = _fitted_model_and_customer()

    result = predict_churn(model, customer)

    assert 0 <= result["probability"] <= 1
