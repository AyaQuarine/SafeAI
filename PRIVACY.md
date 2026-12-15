# Privacy and data handling

## Current behavior

The browser records microphone audio and sends it to the local FastAPI
endpoint at `http://127.0.0.1:8000/predict`. The server writes the upload to a
temporary file, processes it, and deletes the file in a `finally` block.

The current application does not intentionally store recordings, predictions,
or identifiers in a database. It does not intentionally use analytics,
advertising, or third-party inference services.

The threat-risk indicator must not be used to profile or identify an unaware
person. If an organization uses it in meetings or public areas, it must define
notice, consent or lawful basis, purpose limitation, retention, access
controls, appeal, and deletion procedures before deployment.

## Deployment requirements

The local-only behavior is not a substitute for a privacy assessment. Before
using the application with real users:

- Obtain informed, specific consent before microphone access.
- Explain what is processed, where it is sent, how long it is retained, and
  who can access it.
- Disable or minimize server logs containing recordings or identifying data.
- Define deletion schedules and provide a user-visible deletion process.
- Encrypt network traffic when deploying beyond a trusted local machine.
- Authenticate and authorize access if the API is exposed to a network.
- Apply retention limits and document any backups or diagnostic copies.
- Perform a data-protection impact assessment where required by applicable law.
- Do not collect recordings from minors or vulnerable people without
  appropriate consent and safeguarding.

## Sensitive-data guidance

Voice recordings can reveal identity, health, emotion, accent, language,
location, and other sensitive attributes. Do not use a recording as a
biometric identifier or combine it with unrelated personal data without an
explicit legal and ethical basis.

The system should be configured to minimize data:

- process only the minimum required audio duration;
- avoid permanent storage by default;
- avoid collecting names or account identifiers;
- use short-lived temporary files and secure deletion;
- restrict access to model and application infrastructure;
- document and monitor any changes to retention or external services.

## Security controls

The API currently limits file type, upload size, and duration. A production
deployment should also add:

- authentication and authorization;
- request-rate limits;
- secure TLS configuration;
- malware/content scanning where appropriate;
- dependency vulnerability monitoring;
- audit logs that exclude audio content and sensitive metadata;
- incident response and breach notification procedures.
