package plugins

import _ "embed"

//go:embed thor-nvfp4/sitecustomize.py
var ThorNVFP4Sitecustomize []byte

//go:embed thor-nvfp4/inkling_thor_nvfp4.py
var ThorNVFP4Adapter []byte
