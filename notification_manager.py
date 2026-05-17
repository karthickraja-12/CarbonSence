import os
import json
import uuid
from datetime import datetime

class NotificationManager:
    """
    Manages in-app notifications for the AI Energy Platform.
    Stores alerts in a JSON file for persistence.
    """
    
    def __init__(self, storage_path):
        self.storage_path = storage_path
        self._ensure_storage_exists()

    def _ensure_storage_exists(self):
        """Creates the storage file if it doesn't exist."""
        if not os.path.exists(self.storage_path):
            with open(self.storage_path, 'w') as f:
                json.dump([], f)

    def _load_alerts(self):
        """Loads alerts from the JSON storage."""
        try:
            with open(self.storage_path, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _save_alerts(self, alerts):
        """Saves alerts to the JSON storage."""
        with open(self.storage_path, 'w') as f:
            json.dump(alerts, f, indent=4)

    def create_alert(self, type_name, message, severity="Info", source="System"):
        """
        Creates a new alert and persists it.
        
        Args:
            type_name: Category of alert (e.g., 'Anomaly', 'Forecast', 'System')
            message: Descriptive text
            severity: 'Low', 'Medium', 'High', 'Critical'
            source: Where the alert originated
        """
        alerts = self._load_alerts()
        
        # Check if a similar alert (same message and type) was created in the last 15 minutes to avoid spam
        now = datetime.now()
        for a in alerts:
            if a['message'] == message and a['type'] == type_name:
                dt = datetime.fromisoformat(a['timestamp'])
                if (now - dt).total_seconds() < 900: # 15 mins
                    return a['id']

        new_alert = {
            "id": str(uuid.uuid4())[:8],
            "type": type_name,
            "message": message,
            "severity": severity,
            "source": source,
            "timestamp": datetime.now().isoformat(),
            "read": False
        }
        
        # Keep only the last 50 alerts to prevent file from growing too large
        alerts.insert(0, new_alert)
        alerts = alerts[:50]
        
        self._save_alerts(alerts)
        return new_alert['id']

    def get_unread_alerts(self):
        """Returns all unread alerts."""
        alerts = self._load_alerts()
        return [a for a in alerts if not a['read']]

    def get_all_alerts(self):
        """Returns all alerts."""
        return self._load_alerts()

    def mark_as_read(self, alert_id):
        """Marks a specific alert as read."""
        alerts = self._load_alerts()
        for a in alerts:
            if a['id'] == alert_id:
                a['read'] = True
                break
        self._save_alerts(alerts)
        return True

    def mark_all_as_read(self):
        """Marks all alerts as read."""
        alerts = self._load_alerts()
        for a in alerts:
            a['read'] = True
        self._save_alerts(alerts)
        return True
