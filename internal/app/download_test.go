package app

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const testEvent = "494c95ef-dac3-47e7-afa2-e987d974c0af"

func opencastServer(t *testing.T, handler http.HandlerFunc) string {
	t.Helper()
	srv := httptest.NewTLSServer(handler)
	t.Cleanup(srv.Close)
	saved := opencastHTTP
	opencastHTTP = srv.Client()
	t.Cleanup(func() { opencastHTTP = saved })
	t.Setenv("SLIDEGEIST_OPENCAST_SESSION", t.TempDir()+"/missing.json")
	return srv.URL + "/play/" + testEvent
}

func TestResolveOpencastReportsExpiredSession(t *testing.T) {
	url := opencastServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	})
	media, _, err := resolveOpencast(url)
	if media != "" || err == nil || !strings.Contains(err.Error(), "HTTP 401") {
		t.Fatalf("media %q, err %v; want an error naming HTTP 401", media, err)
	}
}

func TestResolveOpencastFindsMP4WithoutError(t *testing.T) {
	url := opencastServer(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		w.Write([]byte(`{"result":[{"mediapackage":{"media":{"track":[{"url":"https://x/static/a.mp4","size":5}]}}}]}`))
	})
	media, _, err := resolveOpencast(url)
	if media != "https://x/static/a.mp4" || err != nil {
		t.Fatalf("media %q, err %v; want the MP4 and no error", media, err)
	}
}
