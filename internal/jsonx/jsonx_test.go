package jsonx

import (
	"encoding/json"
	"testing"
)

// Expected strings are Python 3 repr() output.
func TestFormatFloatMatchesPythonRepr(t *testing.T) {
	cases := map[float64]string{
		0: "0.0", 1: "1.0", -0.5: "-0.5", 0.48: "0.48", 123.456: "123.456", 1234567: "1234567.0",
		0.0001: "0.0001", 0.00001: "1e-05", 1.5e-7: "1.5e-07", 1e16: "1e+16", 1234567890123456: "1234567890123456.0",
		1.0 / 3: "0.3333333333333333", 5401.92: "5401.92", 2.5e20: "2.5e+20",
	}
	for in, want := range cases {
		if got := FormatFloat(in); got != want {
			t.Errorf("FormatFloat(%v) = %s, want %s", in, got, want)
		}
	}
}

func TestObjectKeepsOrderAndUntouchedText(t *testing.T) {
	var o Object
	if err := json.Unmarshal([]byte(`{"b": 1.0, "a": [0.0, 2.50], "c": "x"}`), &o); err != nil {
		t.Fatal(err)
	}
	if err := o.Set("a", []Float{3}); err != nil {
		t.Fatal(err)
	}
	o.Set("d", "<&>")
	data, err := MarshalIndent(o)
	if err != nil {
		t.Fatal(err)
	}
	want := "{\n  \"b\": 1.0,\n  \"a\": [\n    3.0\n  ],\n  \"c\": \"x\",\n  \"d\": \"<&>\"\n}\n"
	if string(data) != want {
		t.Fatalf("got\n%s\nwant\n%s", data, want)
	}
}
