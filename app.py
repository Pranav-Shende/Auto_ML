from flask import Flask
from config import Config
from routes.main_routes import main_bp
from routes.upload_routes import upload_bp
from routes.training_routes import training_bp
from routes.prediction_routes import prediction_bp


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Register blueprints
    app.register_blueprint(main_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(training_bp)
    app.register_blueprint(prediction_bp)
    
    # Error handlers for clean UX
    @app.errorhandler(413)
    def file_too_large(e):
        return "File exceeds the 25 MB upload limit.", 413
    
    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, port=5000)