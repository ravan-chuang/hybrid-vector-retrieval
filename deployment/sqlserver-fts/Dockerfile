FROM ubuntu:24.04 AS extractor

COPY mssql-server-fts.deb /tmp/mssql-server-fts.deb
COPY SHA256SUMS /tmp/SHA256SUMS

RUN cd /tmp && sha256sum -c SHA256SUMS

RUN mkdir -p /fts-root \
    && dpkg-deb -x /tmp/mssql-server-fts.deb /fts-root

FROM mcr.microsoft.com/mssql/server@sha256:05644dad1266ca3d445d1e8f6d2ebb9a6a03df9a39376e0f7b48917356dca9d9

USER root

COPY --from=extractor \
    /fts-root/opt/mssql/lib/sqlservr.fts.sfp \
    /opt/mssql/lib/sqlservr.fts.sfp

COPY --from=extractor \
    /fts-root/opt/mssql/misc/semanticsdb.bak \
    /opt/mssql/misc/semanticsdb.bak

RUN chown mssql:mssql \
    /opt/mssql/lib/sqlservr.fts.sfp \
    /opt/mssql/misc/semanticsdb.bak

USER mssql
