from django.apps import AppConfig


class ViewerConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'viewer'

    def ready(self):
        from .passive_worker import passive_daemon, should_autostart_daemon
        from .device_sync_engine import device_sync_watcher, should_autostart_device_watcher

        if should_autostart_daemon():
            passive_daemon.start()
        if should_autostart_device_watcher():
            device_sync_watcher.start()
