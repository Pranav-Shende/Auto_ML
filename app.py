import os
from flask import Flask
from config import Config
from routes.main_routes import main_bp
from routes.upload_routes import upload_bp
from routes.training_routes import training_bp
from routes.prediction_routes import prediction_bp


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # Ensure runtime directories exist on fresh container boots
    for folder in (
        app.config["UPLOAD_FOLDER"],
        app.config["INSTANCE_FOLDER"],
        app.config["SAVED_MODELS_FOLDER"],
    ):
        folder.mkdir(parents=True, exist_ok=True)

    app.register_blueprint(main_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(training_bp)
    app.register_blueprint(prediction_bp)
    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)