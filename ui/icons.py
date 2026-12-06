"""Lucide icons (https://lucide.dev, ISC license) as inline SVG.

Streamlit labels accept Markdown images, so each icon is embedded as a data URI
and no extra package is needed.
"""

from __future__ import annotations

from base64 import b64encode

# Mid grey stays readable on both the light and the dark theme.
NEUTRAL = "#808495"
WHITE = "#ffffff"

_SHAPES = {
    "car": '<path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4'
           '-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 '
           '1 1 1h2"/><circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "disc": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="2"/>',
    "thermometer": '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>',
    "sliders": '<path d="M20 7h-9"/><path d="M14 17H5"/><circle cx="17" cy="17" r="3"/>'
               '<circle cx="7" cy="7" r="3"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "book": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
            '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "play": '<polygon points="6 3 20 12 6 21 6 3"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
                '<polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
}


def svg(name: str, color: str = NEUTRAL, size: int = 24) -> str:
    """
    Purpose: Build the SVG markup of one icon.
    Args:    name: Icon key defined in this module. color: Stroke colour. size: Width and height in
             pixels.
    Returns: An SVG document as a string.
    """
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{_SHAPES[name]}</svg>'
    )


def label(name: str, text: str, color: str = NEUTRAL, size: int = 18) -> str:
    """Prefix a Streamlit Markdown label with an icon."""
    encoded = b64encode(svg(name, color, size).encode()).decode()

    return f"![](data:image/svg+xml;base64,{encoded}) {text}"
