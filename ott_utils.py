import urllib.parse
import pandas as pd

# Mapping of platform names to official website base URLs
OTT_URL_MAP = {
    "netflix": "https://www.netflix.com",
    "netflix kids": "https://www.netflix.com",
    "amazon prime video": "https://www.primevideo.com",
    "amazon prime video with ads": "https://www.primevideo.com",
    "amazon mx player": "https://www.primevideo.com",
    "amazon video": "https://www.primevideo.com",
    "jiohotstar": "https://www.hotstar.com",
    "zee5": "https://www.zee5.com",
    "sony liv": "https://www.sonyliv.com",
    "apple tv": "https://tv.apple.com",
    "apple tv store": "https://tv.apple.com",
    "apple tv amazon channel": "https://tv.apple.com",
    "lionsgate play": "https://lionsgateplay.com",
    "lionsgate play amazon channel": "https://lionsgateplay.com",
    "lionsgate play apple tv channel": "https://lionsgateplay.com",
    "mx player": "https://www.mxplayer.in",
    "aha": "https://www.aha.video",
    "sun nxt": "https://www.sunnxt.com",
    "hoichoi": "https://www.hoichoi.tv",
    "hoichoi amazon channel": "https://www.hoichoi.tv",
    "mubi": "https://mubi.com",
    "mubi amazon channel": "https://mubi.com",
    "crunchyroll": "https://www.crunchyroll.com",
    "crunchyroll amazon channel": "https://www.crunchyroll.com",
    "discovery+": "https://www.discoveryplus.in",
    "discovery+ amazon channel": "https://www.discoveryplus.in",
    "hungama play": "https://www.hungama.com",
    "shemaroome": "https://www.shemaroome.com",
    "chaupal amazon channel": "https://chaupal.tv",
    "manoramamax": "https://www.manoramamax.com",
    "manoramamax amazon channel": "https://www.manoramamax.com",
    "epic on": "https://www.epicon.in",
    "tata play": "https://www.tataplay.com",
}

# Color palette / styling configuration for OTT badges
OTT_BRANDING = {
    "netflix": {
        "color": "#E50914",
        "bg_gradient": "from-red-600 to-red-800",
        "border": "border-red-500/40",
        "text": "text-white",
        "short_name": "Netflix"
    },
    "amazon prime video": {
        "color": "#00A8E1",
        "bg_gradient": "from-blue-600 to-cyan-600",
        "border": "border-blue-500/40",
        "text": "text-white",
        "short_name": "Prime Video"
    },
    "jiohotstar": {
        "color": "#0F86DC",
        "bg_gradient": "from-blue-700 via-indigo-600 to-cyan-500",
        "border": "border-blue-400/40",
        "text": "text-white",
        "short_name": "JioHotstar"
    },
    "zee5": {
        "color": "#A033FF",
        "bg_gradient": "from-purple-600 to-pink-600",
        "border": "border-purple-500/40",
        "text": "text-white",
        "short_name": "ZEE5"
    },
    "sony liv": {
        "color": "#FF6B00",
        "bg_gradient": "from-orange-600 to-amber-500",
        "border": "border-orange-500/40",
        "text": "text-white",
        "short_name": "SonyLIV"
    },
    "apple tv": {
        "color": "#A3AAAE",
        "bg_gradient": "from-slate-700 to-gray-900",
        "border": "border-slate-400/40",
        "text": "text-white",
        "short_name": "Apple TV"
    },
    "lionsgate play": {
        "color": "#D4AF37",
        "bg_gradient": "from-amber-600 to-yellow-600",
        "border": "border-amber-500/40",
        "text": "text-white",
        "short_name": "Lionsgate"
    }
}

def parse_ott_platforms(ott_str):
    """
    Parses a semicolon-separated OTT platform string into a clean list of unique platform names.
    e.g., 'Amazon Prime Video; Lionsgate Play' -> ['Amazon Prime Video', 'Lionsgate Play']
    """
    if not isinstance(ott_str, str) or pd.isna(ott_str) or not ott_str.strip():
        return []
    
    platforms = [p.strip() for p in ott_str.split(";") if p.strip()]
    
    # Deduplicate while preserving original casing order
    seen = set()
    unique_platforms = []
    for p in platforms:
        p_lower = p.lower()
        if p_lower not in seen:
            seen.add(p_lower)
            unique_platforms.append(p)
            
    return unique_platforms

def get_ott_direct_link(platform_name, series_title=""):
    """
    Maps a platform name to its official direct URL or fallback search URL.
    """
    if not platform_name:
        return "https://www.google.com"
        
    p_lower = platform_name.strip().lower()
    
    # Exact match in mapping
    if p_lower in OTT_URL_MAP:
        return OTT_URL_MAP[p_lower]
        
    # Substring matching for amazon / netflix / hotstar / apple / etc.
    if "netflix" in p_lower:
        return "https://www.netflix.com"
    elif "prime" in p_lower or "amazon" in p_lower:
        return "https://www.primevideo.com"
    elif "hotstar" in p_lower:
        return "https://www.hotstar.com"
    elif "zee5" in p_lower or "zee" in p_lower:
        return "https://www.zee5.com"
    elif "sony" in p_lower:
        return "https://www.sonyliv.com"
    elif "apple" in p_lower:
        return "https://tv.apple.com"
    elif "lionsgate" in p_lower:
        return "https://lionsgateplay.com"
    elif "aha" in p_lower:
        return "https://www.aha.video"
    elif "sun nxt" in p_lower:
        return "https://www.sunnxt.com"
    elif "hoichoi" in p_lower:
        return "https://www.hoichoi.tv"
    elif "mubi" in p_lower:
        return "https://mubi.com"
    elif "crunchyroll" in p_lower:
        return "https://www.crunchyroll.com"

    # Fallback to Google Search redirect for specific show on platform
    query = f"Watch {series_title} on {platform_name}".strip()
    return f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"

def get_platform_badge_info(platform_name):
    """
    Returns styling dictionary for platform badge.
    """
    if not platform_name:
        return {
            "name": "StreamPulse",
            "bg_gradient": "from-red-600 to-purple-600",
            "border": "border-red-500/40",
            "text": "text-white"
        }
        
    p_lower = platform_name.strip().lower()
    for key, info in OTT_BRANDING.items():
        if key in p_lower:
            return {
                "name": info["short_name"],
                "bg_gradient": info["bg_gradient"],
                "border": info["border"],
                "text": info["text"]
            }
            
    return {
        "name": platform_name,
        "bg_gradient": "from-gray-700 to-slate-800",
        "border": "border-gray-500/40",
        "text": "text-gray-200"
    }
