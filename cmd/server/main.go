package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"time"
)

type ModelArtifact struct {
	ModelVersion string         `json:"model_version"`
	FeatureOrder []string       `json:"feature_order"`
	ScalerMean   []float64      `json:"scaler_mean"`
	ScalerScale  []float64      `json:"scaler_scale"`
	Weights      []float64      `json:"weights"`
	Intercept    float64        `json:"intercept"`
	Threshold    float64        `json:"threshold"`
	TestMetrics  map[string]any `json:"test_metrics,omitempty"`
}

type Scorer struct {
	artifact ModelArtifact
	indexMap map[string]int
}

func NewScorer(path string) (*Scorer, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read model artifact: %w", err)
	}

	var art ModelArtifact
	if err := json.Unmarshal(raw, &art); err != nil {
		return nil, fmt.Errorf("parse model artifact: %w", err)
	}

	n := len(art.FeatureOrder)
	if n == 0 ||
		len(art.ScalerMean) != n ||
		len(art.ScalerScale) != n ||
		len(art.Weights) != n {
		return nil, errors.New("invalid model artifact: feature and parameter lengths must match")
	}

	idxMap := make(map[string]int, n)
	for i, name := range art.FeatureOrder {
		idxMap[name] = i
	}

	return &Scorer{
		artifact: art,
		indexMap: idxMap,
	}, nil
}

func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1.0 / (1.0 + math.Exp(-z))
	}
	ez := math.Exp(z)
	return ez / (1.0 + ez)
}

func (s *Scorer) PredictProbability(features map[string]float64) (float64, error) {
	if len(features) != len(s.artifact.FeatureOrder) {
		return 0, fmt.Errorf("expected %d features, got %d", len(s.artifact.FeatureOrder), len(features))
	}

	z := s.artifact.Intercept
	for name, idx := range s.indexMap {
		val, ok := features[name]
		if !ok || math.IsNaN(val) || math.IsInf(val, 0) {
			return 0, fmt.Errorf("missing or non-finite feature: %s", name)
		}
		scaled := (val - s.artifact.ScalerMean[idx]) / s.artifact.ScalerScale[idx]
		z += s.artifact.Weights[idx] * scaled
	}
	return sigmoid(z), nil
}

type PredictRequest struct {
	EntityID string             `json:"entity_id"`
	Features map[string]float64 `json:"features"`
}

type PredictResponse struct {
	EntityID         string  `json:"entity_id,omitempty"`
	FaultProbability float64 `json:"fault_probability"`
	Alert            bool    `json:"alert"`
	Threshold        float64 `json:"threshold"`
	ModelVersion     string  `json:"model_version"`
}

func main() {
	modelPath := os.Getenv("MODEL_PATH")
	if modelPath == "" {
		modelPath = "artifacts/model.json"
	}

	addr := os.Getenv("ADDR")
	if addr == "" {
		addr = ":8080"
	}

	scorer, err := NewScorer(modelPath)
	if err != nil {
		log.Fatalf("failed to initialize scorer: %v", err)
	}

	mux := http.NewServeMux()

	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":        "ok",
			"model_version": scorer.artifact.ModelVersion,
			"features":      len(scorer.artifact.FeatureOrder),
		})
	})

	mux.HandleFunc("POST /predict", func(w http.ResponseWriter, r *http.Request) {
		var req PredictRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, `{"error":"invalid JSON body"}`, http.StatusBadRequest)
			return
		}

		prob, err := scorer.PredictProbability(req.Features)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}

		resp := PredictResponse{
			EntityID:         req.EntityID,
			FaultProbability: math.Round(prob*10000) / 10000,
			Alert:            prob >= scorer.artifact.Threshold,
			Threshold:        scorer.artifact.Threshold,
			ModelVersion:     scorer.artifact.ModelVersion,
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	})

	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
	}

	log.Printf("MedEquipGuard Go server listening on %s (model=%s)", addr, scorer.artifact.ModelVersion)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("server error: %v", err)
	}
}
