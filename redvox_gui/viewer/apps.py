from django.apps import AppConfig


class ViewerConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'viewer'

    def ready(self):
        from .passive_worker import passive_daemon, should_autostart_daemon

        if should_autostart_daemon():
            passive_daemon.start()
