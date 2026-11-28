package lpk

import (
	"fmt"
	"net/http"
	"strings"
)

func boolPtr(v bool) *bool { return &v }

func effectiveAutoStartValue(v *bool) bool {
	if v == nil {
		return true
	}
	return *v
}

func parseAutoStartQueryParam(r *http.Request) (bool, error) {
	raw := strings.TrimSpace(r.URL.Query().Get("autoStart"))
	if raw == "" {
		return true, nil
	}
	switch strings.ToLower(raw) {
	case "true", "1", "yes":
		return true, nil
	case "false", "0", "no":
		return false, nil
	default:
		return false, fmt.Errorf("autoStart must be true or false")
	}
}
