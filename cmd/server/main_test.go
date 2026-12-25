package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func writeTestArtifact(t *testing.T) string {
	t.Helper()
	art := ModelArtifact{
		ModelVersion: "test-v1",
		FeatureOrder: []string{"f1", "f2"},
		ScalerMean:   []float64{0, 0},
		ScalerScale:  []float64{1, 1},
		Weights:      []float64{2.0, -1.0},
		Intercept:    0.0,
		Threshold:    0.5,
	}
	raw, err := json.Marshal(art)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestPredictEndpoint(t *testing.T) {
	scorer, err := NewScorer(writeTestArtifact(t))
	if err != nil {
		t.Fatal(err)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("POST /predict", func(w http.ResponseWriter, r *http.Request) {
		var req PredictRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, `{"error":"invalid JSON body"}`, http.StatusBadRequest)
			return
		}
		prob, err := scorer.PredictProbability(req.Features)
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}
		_ = json.NewEncoder(w).Encode(PredictResponse{
			EntityID:         req.EntityID,
			FaultProbability: prob,
			Alert:            prob >= scorer.artifact.Threshold,
			Threshold:        scorer.artifact.Threshold,
			ModelVersion:     scorer.artifact.ModelVersion,
		})
	})

	body := bytes.NewBufferString(`{"entity_id":"ENG-001","features":{"f1":1.5,"f2":0.1}}`)
	req := httptest.NewRequest(http.MethodPost, "/predict", body)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var resp PredictResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if !resp.Alert || resp.FaultProbability <= 0.5 {
		t.Fatalf("unexpected prediction: %+v", resp)
	}
}
