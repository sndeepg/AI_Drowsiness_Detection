from datetime import datetime
def simulated_gps():
    return {"status":"SIMULATED","latitude":25.4358,"longitude":81.8463,"map_url":"https://maps.google.com/?q=25.4358,81.8463"}
def emergency_message(score,risk):
    g=simulated_gps()
    return {"status":"GENERATED (SIMULATION)","recipient":"Fleet Manager / Emergency Contact","time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"message":f"Driver fatigue alert: {risk} risk. Score: {score}/100. Location: {g['map_url']}"}
