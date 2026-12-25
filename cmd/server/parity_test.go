package main

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
	"testing"
)

//go:embed testdata/parity_fixture.json
var parityFixtureJSON []byte

type parityArtifact struct {
	ModelVersion string    `json:"model_version"`
	FeatureOrder []string  `json:"feature_order"`
	ScalerMean   []float64 `json:"scaler_mean"`
	ScalerScale  []float64 `json:"scaler_scale"`
	Weights      []float64 `json:"weights"`
	Intercept    float64   `json:"intercept"`
	Threshold    float64   `json:"threshold"`
}

type parityFixture struct {
	Artifact parityArtifact `json:"artifact"`
	Cases    []struct {
		Name         string             `json:"name"`
		Features     map[string]float64 `json:"features"`
		ExpectedProb float64            `json:"expected_prob"`
	} `json:"cases"`
}

func predictProbability(art parityArtifact, features map[string]float64) (float64, error) {
	n := len(art.FeatureOrder)
	if len(art.ScalerMean) != n || len(art.ScalerScale) != n || len(art.Weights) != n {
		return 0, fmt.Errorf("artifact dimension mismatch: expected %d features", n)
	}

	z := art.Intercept
	for i, name := range art.FeatureOrder {
		val, ok := features[name]
		if !ok {
			return 0, fmt.Errorf("missing feature %q", name)
		}
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return 0, fmt.Errorf("non-finite feature %q", name)
		}
		scale := art.ScalerScale[i]
		if scale == 0 {
			scale = 1
		}
		scaled := (val - art.ScalerMean[i]) / scale
		z += art.Weights[i] * scaled
	}

	return 1.0 / (1.0 + math.Exp(-z)), nil
}

func TestPredictProbabilityMatchesSklearnFixture(t *testing.T) {
	var fixture parityFixture
	if err := json.Unmarshal(parityFixtureJSON, &fixture); err != nil {
		t.Fatalf("unmarshal parity fixture: %v", err)
	}
	if len(fixture.Cases) == 0 {
		t.Fatal("parity fixture has no cases")
	}

	const tol = 1e-6
	for _, tc := range fixture.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			got, err := predictProbability(fixture.Artifact, tc.Features)
			if err != nil {
				t.Fatalf("predictProbability(%s): %v", tc.Name, err)
			}

			diff := math.Abs(got - tc.ExpectedProb)
			if diff > tol {
				t.Fatalf("got %.10f, want %.10f (diff=%.3e)", got, tc.ExpectedProb, diff)
			}

			wantAlert := tc.ExpectedProb >= fixture.Artifact.Threshold
			gotAlert := got >= fixture.Artifact.Threshold
			if gotAlert != wantAlert {
				t.Fatalf("alert mismatch: got %v, want %v", gotAlert, wantAlert)
			}
		})
	}
}
