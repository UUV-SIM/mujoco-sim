# Configurable station qualification

## Previous paths

```mermaid
flowchart LR
  A[Viser setup] --> B{Stock preset?}
  B -->|Yes| C[Runner profile and model]
  C --> D[SimulationStepRuntime 2000 Hz]
  D --> E[RPM curves and native sensors]
  B -->|No| F[station_plant 100 Hz]
  F --> G[Plant 500 Hz and six-channel allocation]
  G --> H[Separate ideal sensor samples]
```

## Target and boundary

```mermaid
flowchart LR
  A[Validated setup] --> B[Hull, mounted payload, environment]
  A --> C[ArduSub frame and named motor order]
  B --> D[Runner profile and model]
  C --> D
  D --> E[SimulationStepRuntime]
  E --> F[Shared motor and hydrodynamic loads]
  F --> G[One selected solver step]
  G --> H[Native sensor clock and optional payload]
  H --> I[Zenoh, FCU feedback and Viser]
  I --> E
```

Keep the launch engine, device, motor tables and simulation clock. A hull selects physical sites, displacement, coefficients and firmware channels. A world supplies contact and acoustic surfaces. The payload adds link loads and observations. The stock scene remains the numerical reference. Scripted mission recordings are versioned separately so existing results remain reproducible.
