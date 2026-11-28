# Hand-Tracking Passcode Recognition Prototype

A historical Python computer-vision project exploring a gesture-based passcode interface. The prototype uses a webcam stream, OpenCV-based fist detection, and a simple character-recognition pipeline to let a user draw a sequence of characters as a passcode.

> **Status: Archived learning project / proof of concept.** This repository is retained for reference and is not suitable for authentication, security-sensitive use, or deployment.

## Project overview

The application combines:

- **Flask** for the web interface and HTTP routes.
- **Flask-SocketIO** for communicating webcam frames and gesture updates between the browser and server.
- **OpenCV** for image processing and fist detection using the Haar cascade in `fist.xml`.
- **OpenCV KNN** for classifying character images using the supplied training data in `classifications.txt` and `flattened_images.txt`.
- **SQLite** for the prototype's user and passcode records.

The intended interaction is to open the web interface, provide a username/ID, draw a character sequence using the detected hand gesture, and compare the resulting sequence with the stored prototype record.

## Repository contents

| Path | Purpose |
|---|---|
| `app.py` | Flask application, webcam/gesture handling, and recognition flow |
| `templates/` | Login, signup, drawing, and result pages |
| `fist.xml` | Haar cascade classifier used for fist detection |
| `classifications.txt` | Character labels for the KNN classifier |
| `flattened_images.txt` | Flattened training samples for character recognition |
| `requirements.txt` | Python dependencies from the original development environment |
| `blank.jpg`, `training_chars*.png` | Supporting image assets |

## Historical implementation flow

1. The browser opens the Flask application.
2. Webcam frames are sent to the server through the Socket.IO connection.
3. OpenCV processes the frames and detects a fist gesture.
4. Detected movement is used to form a character or drawing.
5. The character-recognition pipeline classifies the drawing using the supplied training data.
6. The prototype compares the resulting sequence with a stored record.

Detection and recognition quality depend on camera position, lighting, background, hand visibility, and the original training samples.

## Running the project

This codebase reflects an older development environment and dependency set. It has not been modernised or validated against current Python, Flask, OpenCV, or browser versions.

The original application expects a local SQLite database named `passcode.db`. **That database is intentionally not included in this repository.** It was removed during a security cleanup because it contained potentially personal information. Consequently, the application is not runnable end-to-end from a fresh checkout without a safe, newly created local database and a reviewed schema.

Do not restore an old copy of the database or commit any database containing personal information. Do not use real names, email addresses, phone numbers, credentials, or other personal data for testing.

## Security and limitations

This is an educational prototype, not a secure authentication system. The original implementation has known limitations, including:

- A hard-coded Flask secret key.
- Mutable process-global state for user and gesture data.
- User information passed through GET request parameters.
- SQL statements assembled using string interpolation.
- No production-grade authentication, session isolation, or authorization model.
- Legacy dependencies and development-era configuration.

The hand-drawn character sequence should not be treated as a cryptographically secure password. Do not expose this application to the public internet or use it to protect accounts, devices, or sensitive information.

A production-quality successor would require a security redesign, parameterized database access, proper password hashing and session management, CSRF protection, input validation, dependency upgrades, and automated tests.

## Project context

This repository documents an early experiment in combining hand gestures, computer vision, and a browser-based interface. It is preserved as a learning reference rather than maintained software.
