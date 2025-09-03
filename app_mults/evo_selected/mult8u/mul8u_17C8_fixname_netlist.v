/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 19:42:52 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n89, n90, n91, n92, n93, n94, n95, n96, n97, n98, n99, n100, n101,
         n102, n103, n104, n105, n106, n107, n108, n109, n110, n111, n112,
         n113, n115, n116, n117, n118, n119, n120, n121, n122, n123, n124,
         n125, n126, n127, n128, n129, n130, n131, n132, n133, n134, n135,
         n136, n137, n138, n139, n140, n141, n142, n143, n144, n145, n146,
         n147, n148, n149, n150, n151, n152, n153, n154, n155, n156, n157,
         n158, n159, n160, n161, n162, n163, n164, n165, n166, n167, n168,
         n169, n170, n171, n172, n173, n174, n175, n176, n177, n178, n179,
         n180, n181, n182, n183, n184, n185, n186, n187, n188, n189, n190,
         n191, n192, n193, n194;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[2] = out[8];
  assign out[9] = out[8];

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n108), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n107), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n106), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n105), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n104), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n103), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n102), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n101), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n100), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n99), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n98), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n97), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n113), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n112), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n96), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n109), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n95), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n94), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n93), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n110), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n92), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n91), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n90), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n111), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n89), .CLK(clk), .QN(out[0]) );
  TIELOx1_ASAP7_75t_R U113 ( .L(out[3]) );
  AOI22xp33_ASAP7_75t_R U114 ( .A1(w_reg[7]), .A2(in_reg[4]), .B1(w_reg[6]), 
        .B2(in_reg[5]), .Y(n121) );
  AOI21xp33_ASAP7_75t_R U115 ( .A1(n92), .A2(n130), .B(n173), .Y(n157) );
  OAI21xp33_ASAP7_75t_R U116 ( .A1(n133), .A2(n132), .B(n131), .Y(n136) );
  OAI21xp33_ASAP7_75t_R U117 ( .A1(n152), .A2(n151), .B(n150), .Y(n163) );
  OAI22xp33_ASAP7_75t_R U118 ( .A1(n121), .A2(n120), .B1(n119), .B2(n118), .Y(
        n122) );
  OAI21xp33_ASAP7_75t_R U119 ( .A1(in_reg[2]), .A2(n124), .B(n125), .Y(n123)
         );
  AOI21xp33_ASAP7_75t_R U120 ( .A1(n91), .A2(n168), .B(n167), .Y(n184) );
  AOI21xp33_ASAP7_75t_R U121 ( .A1(n140), .A2(n141), .B(n138), .Y(n156) );
  OAI21xp33_ASAP7_75t_R U122 ( .A1(n157), .A2(n156), .B(n111), .Y(n146) );
  OAI21xp33_ASAP7_75t_R U123 ( .A1(n173), .A2(n172), .B(n171), .Y(n175) );
  OAI21xp33_ASAP7_75t_R U124 ( .A1(n148), .A2(n147), .B(n158), .Y(n95) );
  OAI21xp33_ASAP7_75t_R U125 ( .A1(n161), .A2(n160), .B(n174), .Y(n109) );
  OAI21xp33_ASAP7_75t_R U126 ( .A1(n177), .A2(n176), .B(n181), .Y(n96) );
  INVxp33_ASAP7_75t_R U127 ( .A(in[7]), .Y(n108) );
  INVxp33_ASAP7_75t_R U128 ( .A(in[6]), .Y(n107) );
  INVxp33_ASAP7_75t_R U129 ( .A(in[5]), .Y(n106) );
  INVxp33_ASAP7_75t_R U130 ( .A(w[7]), .Y(n102) );
  INVxp33_ASAP7_75t_R U131 ( .A(in[4]), .Y(n105) );
  INVxp33_ASAP7_75t_R U132 ( .A(w[5]), .Y(n100) );
  INVxp33_ASAP7_75t_R U133 ( .A(w[4]), .Y(n99) );
  INVxp33_ASAP7_75t_R U134 ( .A(in[3]), .Y(n104) );
  INVxp33_ASAP7_75t_R U135 ( .A(in[2]), .Y(n103) );
  INVxp33_ASAP7_75t_R U136 ( .A(w[2]), .Y(n97) );
  INVxp33_ASAP7_75t_R U137 ( .A(w[6]), .Y(n101) );
  INVxp33_ASAP7_75t_R U138 ( .A(w[3]), .Y(n98) );
  INVxp33_ASAP7_75t_R U139 ( .A(w_reg[6]), .Y(n186) );
  NAND2xp33_ASAP7_75t_R U140 ( .A(w_reg[7]), .B(in_reg[2]), .Y(n116) );
  INVxp33_ASAP7_75t_R U141 ( .A(in_reg[3]), .Y(n126) );
  OAI21xp33_ASAP7_75t_R U142 ( .A1(n186), .A2(n126), .B(n116), .Y(n115) );
  OAI31xp33_ASAP7_75t_R U143 ( .A1(n186), .A2(n116), .A3(n126), .B(n115), .Y(
        n90) );
  NAND4xp25_ASAP7_75t_R U144 ( .A(w_reg[7]), .B(w_reg[6]), .C(in_reg[5]), .D(
        in_reg[4]), .Y(n110) );
  INVxp33_ASAP7_75t_R U145 ( .A(n110), .Y(n117) );
  INVxp33_ASAP7_75t_R U146 ( .A(in_reg[4]), .Y(n133) );
  NOR2xp33_ASAP7_75t_R U147 ( .A(n186), .B(n133), .Y(n125) );
  OAI211xp5_ASAP7_75t_R U148 ( .A1(n125), .A2(in_reg[2]), .B(w_reg[7]), .C(
        in_reg[3]), .Y(n118) );
  NOR3xp33_ASAP7_75t_R U149 ( .A(n117), .B(n121), .C(n118), .Y(n119) );
  NOR2xp33_ASAP7_75t_R U150 ( .A(n117), .B(n119), .Y(n89) );
  INVxp33_ASAP7_75t_R U151 ( .A(n89), .Y(n120) );
  NAND3xp33_ASAP7_75t_R U152 ( .A(w_reg[5]), .B(in_reg[6]), .C(n122), .Y(n150)
         );
  A2O1A1Ixp33_ASAP7_75t_R U153 ( .A1(w_reg[5]), .A2(in_reg[6]), .B(n122), .C(
        n150), .Y(n152) );
  NAND2xp33_ASAP7_75t_R U154 ( .A(w_reg[7]), .B(in_reg[3]), .Y(n124) );
  OAI31xp33_ASAP7_75t_R U155 ( .A1(in_reg[2]), .A2(n125), .A3(n124), .B(n123), 
        .Y(n128) );
  NAND3xp33_ASAP7_75t_R U156 ( .A(in_reg[5]), .B(w_reg[5]), .C(n128), .Y(n129)
         );
  AOI32xp33_ASAP7_75t_R U157 ( .A1(w_reg[7]), .A2(n126), .A3(in_reg[2]), .B1(
        w_reg[6]), .B2(in_reg[3]), .Y(n131) );
  INVxp33_ASAP7_75t_R U158 ( .A(w_reg[5]), .Y(n132) );
  NOR3xp33_ASAP7_75t_R U159 ( .A(n131), .B(n132), .C(n133), .Y(n135) );
  NAND2xp33_ASAP7_75t_R U160 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n127) );
  HAxp5_ASAP7_75t_R U161 ( .A(n128), .B(n127), .SN(n137) );
  NAND2xp33_ASAP7_75t_R U162 ( .A(n135), .B(n137), .Y(n134) );
  AND2x2_ASAP7_75t_R U163 ( .A(n129), .B(n134), .Y(n151) );
  HAxp5_ASAP7_75t_R U164 ( .A(n152), .B(n151), .SN(n92) );
  NAND2xp33_ASAP7_75t_R U165 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n130) );
  NOR2xp33_ASAP7_75t_R U166 ( .A(n92), .B(n130), .Y(n173) );
  NAND2xp33_ASAP7_75t_R U167 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n140) );
  OAI211xp5_ASAP7_75t_R U168 ( .A1(n135), .A2(n137), .B(n136), .C(n134), .Y(
        n141) );
  NOR2xp33_ASAP7_75t_R U169 ( .A(n137), .B(n136), .Y(n138) );
  NAND2xp33_ASAP7_75t_R U170 ( .A(n157), .B(n156), .Y(n111) );
  NAND4xp25_ASAP7_75t_R U171 ( .A(in_reg[7]), .B(in_reg[5]), .C(w_reg[4]), .D(
        w_reg[2]), .Y(n193) );
  INVxp33_ASAP7_75t_R U172 ( .A(n193), .Y(n148) );
  INVxp33_ASAP7_75t_R U173 ( .A(n138), .Y(n142) );
  NAND3xp33_ASAP7_75t_R U174 ( .A(n140), .B(n142), .C(n141), .Y(n139) );
  A2O1A1Ixp33_ASAP7_75t_R U175 ( .A1(n142), .A2(n141), .B(n140), .C(n139), .Y(
        n144) );
  NAND3xp33_ASAP7_75t_R U176 ( .A(in_reg[7]), .B(w_reg[3]), .C(n144), .Y(n145)
         );
  NAND2xp33_ASAP7_75t_R U177 ( .A(in_reg[7]), .B(w_reg[3]), .Y(n143) );
  HAxp5_ASAP7_75t_R U178 ( .A(n144), .B(n143), .SN(n192) );
  NAND3xp33_ASAP7_75t_R U179 ( .A(in_reg[6]), .B(w_reg[3]), .C(n192), .Y(n191)
         );
  NAND2xp33_ASAP7_75t_R U180 ( .A(n145), .B(n191), .Y(n155) );
  HAxp5_ASAP7_75t_R U181 ( .A(n155), .B(n146), .SN(n147) );
  NAND2xp33_ASAP7_75t_R U182 ( .A(n148), .B(n147), .Y(n158) );
  INVxp33_ASAP7_75t_R U183 ( .A(n111), .Y(n172) );
  NOR2xp33_ASAP7_75t_R U184 ( .A(n173), .B(n172), .Y(n154) );
  NAND2xp33_ASAP7_75t_R U185 ( .A(w_reg[7]), .B(in_reg[5]), .Y(n170) );
  NAND2xp33_ASAP7_75t_R U186 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n169) );
  FAx1_ASAP7_75t_R U187 ( .A(n89), .B(n170), .CI(n169), .SN(n162) );
  NAND2xp33_ASAP7_75t_R U188 ( .A(in_reg[7]), .B(w_reg[5]), .Y(n149) );
  HAxp5_ASAP7_75t_R U189 ( .A(n162), .B(n149), .SN(n164) );
  INVxp33_ASAP7_75t_R U190 ( .A(n164), .Y(n153) );
  HAxp5_ASAP7_75t_R U191 ( .A(n153), .B(n163), .SN(n171) );
  HAxp5_ASAP7_75t_R U192 ( .A(n154), .B(n171), .SN(n161) );
  OAI211xp5_ASAP7_75t_R U193 ( .A1(n157), .A2(n156), .B(n155), .C(n111), .Y(
        n159) );
  NAND2xp33_ASAP7_75t_R U194 ( .A(n159), .B(n158), .Y(n160) );
  NAND2xp33_ASAP7_75t_R U195 ( .A(n161), .B(n160), .Y(n174) );
  NAND2xp33_ASAP7_75t_R U196 ( .A(w_reg[7]), .B(in_reg[6]), .Y(n91) );
  NAND3xp33_ASAP7_75t_R U197 ( .A(in_reg[7]), .B(w_reg[5]), .C(n162), .Y(n166)
         );
  NAND2xp33_ASAP7_75t_R U198 ( .A(n164), .B(n163), .Y(n165) );
  NAND2xp33_ASAP7_75t_R U199 ( .A(n166), .B(n165), .Y(n179) );
  NAND2xp33_ASAP7_75t_R U200 ( .A(in_reg[7]), .B(w_reg[6]), .Y(n168) );
  NOR2xp33_ASAP7_75t_R U201 ( .A(n91), .B(n168), .Y(n167) );
  MAJIxp5_ASAP7_75t_R U202 ( .A(n89), .B(n170), .C(n169), .Y(n183) );
  HAxp5_ASAP7_75t_R U203 ( .A(n184), .B(n183), .SN(n178) );
  HAxp5_ASAP7_75t_R U204 ( .A(n179), .B(n178), .SN(n177) );
  NAND2xp33_ASAP7_75t_R U205 ( .A(n175), .B(n174), .Y(n176) );
  NAND2xp33_ASAP7_75t_R U206 ( .A(n177), .B(n176), .Y(n181) );
  INVxp33_ASAP7_75t_R U207 ( .A(n178), .Y(n180) );
  NAND2xp33_ASAP7_75t_R U208 ( .A(n180), .B(n179), .Y(n182) );
  NAND2xp33_ASAP7_75t_R U209 ( .A(n182), .B(n181), .Y(n188) );
  INVxp33_ASAP7_75t_R U210 ( .A(in_reg[7]), .Y(n187) );
  NAND2xp33_ASAP7_75t_R U211 ( .A(n184), .B(n183), .Y(n185) );
  OAI31xp33_ASAP7_75t_R U212 ( .A1(n91), .A2(n187), .A3(n186), .B(n185), .Y(
        n189) );
  A2O1A1Ixp33_ASAP7_75t_R U213 ( .A1(w_reg[7]), .A2(n188), .B(n189), .C(
        in_reg[7]), .Y(n113) );
  AND2x2_ASAP7_75t_R U214 ( .A(in_reg[7]), .B(w_reg[7]), .Y(n190) );
  FAx1_ASAP7_75t_R U215 ( .A(n190), .B(n189), .CI(n188), .SN(n112) );
  A2O1A1Ixp33_ASAP7_75t_R U216 ( .A1(w_reg[3]), .A2(in_reg[6]), .B(n192), .C(
        n191), .Y(n94) );
  AND2x2_ASAP7_75t_R U217 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n194) );
  A2O1A1Ixp33_ASAP7_75t_R U218 ( .A1(in_reg[7]), .A2(w_reg[2]), .B(n194), .C(
        n193), .Y(n93) );
endmodule

