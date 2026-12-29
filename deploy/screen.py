"""Wait for the renderer and open a fullscreen WebKit window on the Jetson desktop."""

import time
import urllib.request


def main():
    while True:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8767/status", timeout=3) as r:
                if r.status == 200:
                    break
        except OSError:
            time.sleep(1)

    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("WebKit2", "4.0")
    from gi.repository import Gdk, Gtk, WebKit2

    w = Gtk.Window(title="Painting Jetson")
    web = WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
    w.add(web)
    w.connect("destroy", Gtk.main_quit)

    def key(w, e):
        if e.keyval == Gdk.KEY_Escape:
            w.unfullscreen()
        if e.keyval == Gdk.KEY_F11:
            w.fullscreen()

    w.connect("key-press-event", key)
    web.connect("load-changed", lambda v, event: print(event, v.get_uri()))
    web.connect("notify::title", lambda v, _: w.set_title(v.get_title() or "Painting Jetson"))
    web.load_uri("http://127.0.0.1:8767/")
    w.fullscreen()
    w.show_all()
    w.present()
    web.grab_focus()
    Gtk.main()


if __name__ == "__main__":
    main()
