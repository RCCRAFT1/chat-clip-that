"""
py2app build script for the Film Crop app.

    .venv/bin/python setup.py py2app          -> dist/Film Crop.app   (standalone)
    .venv/bin/python setup.py py2app -A       -> alias build for quick testing
"""
from setuptools import setup

APP = ["film_crop_gui.py"]
OPTIONS = {
    "argv_emulation": False,
    "iconfile": "assets/FilmCrop.icns",
    "packages": ["cv2", "numpy", "rawpy", "PIL", "tifffile"],
    "includes": ["film_crop", "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets"],
    # only the Qt pieces the app uses - keeps the bundle far smaller
    "excludes": ["tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
                 "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore", "PySide6.QtMultimedia",
                 "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtPdf",
                 "matplotlib", "scipy", "pytest", "setuptools", "pip"],
    "plist": {
        "CFBundleName": "Film Crop",
        "CFBundleDisplayName": "Film Crop",
        "CFBundleIdentifier": "local.filmcrop.app",
        "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "1.0.0",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSHumanReadableCopyright": "Film Crop",
        # session files open in the app (double-click / drag onto the icon)
        "CFBundleDocumentTypes": [{
            "CFBundleTypeName": "Film Crop Session",
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": "Alternate",
            "LSItemContentTypes": ["public.json"],
        }],
        "NSDesktopFolderUsageDescription": "Film Crop reads scans and writes crops in folders you choose.",
        "NSDocumentsFolderUsageDescription": "Film Crop reads scans and writes crops in folders you choose.",
        "NSDownloadsFolderUsageDescription": "Film Crop reads scans and writes crops in folders you choose.",
        "NSRemovableVolumesUsageDescription": "Film Crop reads scans from external drives you choose.",
    },
}

setup(
    name="Film Crop",
    app=APP,
    options={"py2app": OPTIONS},
    setup_requires=["py2app"],
)
