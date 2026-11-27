def text_assistant_reply(text, language_code):
    normalized = text.strip().lower()
    if not normalized:
        return ""
    if language_code == "te":
        return "దయచేసి సింక్తో సూచించిన వివరాలను మీ పంట గమనికల్లో రికార్డు చేయండి. ఇది వైద్య లేదా నిర్ధారణ సేవ కాదు."
    if language_code == "hi":
        return "कृपया इस जानकारी को अपनी फसल टिप्पणियों में दर्ज करें। यह चिकित्सा या निश्चित निदान सेवा नहीं है।"
    return "Record the question and any observation in your crop timeline. This text assistant does not provide a verified diagnosis."
