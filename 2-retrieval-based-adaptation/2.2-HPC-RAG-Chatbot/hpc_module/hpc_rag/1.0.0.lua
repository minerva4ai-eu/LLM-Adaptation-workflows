--[[
 This file is part of HPC-RAG software package
 Copyright (C) by the BSC-Support Team, see www.bsc.es

 HPC-RAG is free software: you can redistribute it and/or
 modify it under the terms of the GNU General Public License
 as published by the Free Software Foundation; either version 3
 of the License, or (at your option) any later version.

 HPC-RAG is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 GNU General Public License for more details.

 You should have received a copy of the GNU General Public License
 along with HPC-RAG. If not, see <http://www.gnu.org/licenses/>.

]]--


-- # MUST DEFINE CLUSTER MODULES PATH #
local modules_path = "<path/to/cluster/modules>"
-- ------------------------------------
local name    = "hpc_rag"
local version = "1.0.0"
local home    = pathJoin(modules_path, name, version)

help([[name .. " version " .. version]])

whatis("loads the " .. name .. " " .. version)

if (mode() ~= "whatis") then
  LmodMessage(mode() .. " " .. name .. "/" .. version .. " (PATH)")
end

conflict(name:lower())

prepend_path("PATH", pathJoin(home, "bin"))
